# femto-mini-1.0_26B — what it is and whether inferdna2 can run it

Read-only investigation, 2026-12-23. Target: `S:\qwen4\femto-mini-1.0_26B.gguf`
(6,189,035,712 B = 5.76 GiB, 704 tensors, 69 metadata keys, GGUF v3).
Also present: `S:\qwen4\mmproj-femto-mini-1.0_26B-Q8_0.gguf` (345,910,784 B, vision tower).

## TL;DR

- It is **Inkling-2 family** (`general.architecture = inkling2_loop`), a **looped MoE**
  transformer: 24 physical layers (hidden 2304, 24 q / 8 kv heads x 128, 128 experts
  top-8, FFN 1152), where layers 6..17 are run **3 passes** (48 cache slots), plus
  depth-attention residual mixing, short convolutions, relative-position bias
  (no RoPE), attention sinks/qk-clip/gating, **SiTU** activation, and **looped
  cross-pass control MLPs**. 26.07 B params, 5.76 GiB on disk.
- Quantization: **Q3_K** (attention/embeddings/head), **F32** (router, norms, conv,
  rel-bias, loop controls), **BF16** (sink/conv projections), and **PTQ1_0 = ggml
  type 143** (ternary {-1,0,+1}, group 128, 1.75 bpw) for all 48 expert tensors
  (5.35 GB = 87% of the file). The whole model is **Hadamard-folded**
  (`prism.hadamard`, per-weight block sizes 32/256/1024; token embedding is an
  inverse-after-lookup latent table).
- **inferdna2 cannot run it today, at any layer.** `inferdna2 gguf` fails at the
  loader on type 143 (`crates/inf-gguf/src/lib.rs:531`), `ModelConfig` rejects the
  arch string (`crates/inferdna2-model/src/lib.rs:154-166`), and the tokenizer
  rejects `tokenizer.ggml.pre = "inkling2"` (`crates/inferdna2-tokenizer/src/lib.rs:111-118`).
  Beyond those, the forward graph needs ~8 op families that do not exist in
  inferdna2 (relative-bias+sink attention, shortconv on K/V/post/FFN, depth
  residual mix, loop passes + control MLPs, SiTU MoE, Hadamard transforms, PTQ1_0
  GEMV, 48-slot hybrid ISWA KV state).
- **Reference semantics exist upstream**: `llama.cpp` commit
  `b8d32bd4fb5af838843a6616776b9a44dc3ac0b3` (the tree in `tools/ref/llama_tree.json`)
  contains `src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp`,
  `conversion/inkling2.py`, PTQ1_0 in ggml and `prism.hadamard` folding.
  **Caveat:** this model is *newer* than that source: it uses
  `prism.hadamard.weight_block_sizes` (per weight: 32 for `ffn_down_exps`, 1024
  for `attn_output`, 256 otherwise) and folds `attn_rel`, neither of which the
  b8d32 loader accepts (`tools/ref/llama_model.cpp:2303-2358`). The local
  `S:\qwen4\llama` build is older still (rejects ggml type 143: "should be in
  [0, 44)"), so there is **no local oracle** today without building/patching a
  newer llama.cpp.
- **Feasibility:** technically feasible and a good size for the 8 GB RX 6600M
  (~0.63 GB dense + 0.29-0.67 GB KV + ~3.6-4.6 GB expert cache at 4K-16K);
  expert cache ~90-110 of 128 slots/layer. But it is a **new-architecture
  bring-up**, comparable to (a bit smaller than) the qwen4exp effort: roughly
  **5-9 focused dev-days** for loader+config+tokenizer+validated CPU reference,
  then **4-8 weeks** for Vulkan kernels, session/serve integration and parity/perf.

## 1. What this model is

- `general.name = femto-mini-1.0_26B`, `general.size_label = 128x1.8B`
  (128 experts x ~1.8 B active-class weights), `general.license = apache-2.0`,
  `general.tags = ['conversational','image-text-to-text','moe','image-text-to-text']`.
- Arch string `inkling2_loop`; the tokenizer pre-tokenizer `inkling2` and the
  conversion/template names (`thinkingmachines/Inkling-2-Small`,
  `mid`-family chat tokens) identify it as **Thinking Machines' Inkling-2
  architecture**, here in the *looped* variant and a new 26B MoE release.
  Inkling-2 (non-loop) is already known to this workspace's prior art: the
  `seppia` KV table in `docs/PRIOR_ART.md:170` is measured on "Inkling-2-Mini";
  `S:\strata` has `inkling_family.py` / `inkling_tokenizer.py`; and
  `tools/ref/r75_dflash_asset.md:116` already recorded `tokenizer.ggml.pre =
  "inkling2"`. None of that includes an inferdna2 implementation.
- Text backbone only in this GGUF. The vision tower is separate
  (`mmproj-femto-mini-1.0_26B-Q8_0.gguf`, projector type `inkling2v`). No
  MTP/nextn/DSpark/dflash tensors in the file; the loop tensors are not MTP.

## 2. Exact metadata (all 69 keys relevant to inference)

| key | value |
|---|---|
| `general.architecture` | `inkling2_loop` |
| `general.type` / `general.name` | `model` / `femto-mini-1.0_26B` |
| `general.size_label` / `general.file_type` | `128x1.8B` / `32` (inconsistent with content: 32 is BF16 in the standard ftype enum while tensors are Q3_K/PTQ1_0; treat as non-authoritative, do not dispatch on it) |
| `general.quantization_version` | `2` |
| `inkling2_loop.block_count` | `24` (physical layers) |
| `inkling2_loop.context_length` | `1048576` (1M advertised; see KV fit) |
| `inkling2_loop.embedding_length` | `2304` |
| `inkling2_loop.feed_forward_length` / `expert_feed_forward_length` | `1152` / `1152` |
| `inkling2_loop.attention.head_count` | `[24]*24` (per layer) |
| `inkling2_loop.attention.head_count_kv` | `[8]*24` |
| `inkling2_loop.attention.key_length` / `value_length` / `_swa` variants | `128` |
| `inkling2_loop.attention.layer_norm_rms_epsilon` | `1e-6` |
| `inkling2_loop.expert_count` / `expert_used_count` | `128` / `8` |
| `inkling2_loop.expert_weights_scale` | `8.0` (route scale, `route_scale`) |
| `inkling2_loop.activation.situ_beta` / `situ_linear_beta` | `4.0` / `25.0` |
| `inkling2_loop.attn_res.block_size` | `6` |
| `inkling2_loop.final_logit_softcapping` | `30.0` |
| `inkling2_loop.attention.sliding_window` | `1024` |
| `inkling2_loop.attention.sliding_window_pattern` | `[T,T,T,T,T,F]` x4: **full-attention at layers 5, 11, 17, 23**; SWA at the other 20 |
| `inkling2_loop.shortconv.l_cache` | `4` (kernel size 4, state = 3 past taps) |
| `inkling2_loop.rope.dimension_count` | `0` (no RoPE; positions are carried by the relative bias) |
| `inkling2_loop.attention.relative_length` | `16` (`d_rel`, feature width of `attn_rel`) |
| `inkling2_loop.attention.relative_extent` | `1024` (bias table width = max relative distance) |
| `inkling2_loop.attention.qk_clip` | `22.6274166` (`sqrt(512)`) |
| `inkling2_loop.attention.relative_clip` | `8.0` |
| `inkling2_loop.attention.log_scale_floor` / `log_scale_alpha` | `8192` / `0.1` |
| `inkling2_loop.loop.start` / `loop.end` / `loop.count` / `loop.gate_rank` / `loop.varying` | `6` / `18` / `3` / `64` / `false` |
| `inkling2_loop.vocab_size` / `vocab_size_unpadded` | `201024` / `200058` |
| `tokenizer.ggml.model` / `tokenizer.ggml.pre` | `gpt2` / `inkling2` |
| `tokenizer.ggml.tokens` / `token_type` / `merges` | 200,058 / 60 control (type 3) + 199,998 normal (type 1) / 424,413 merges |
| `tokenizer.ggml.eos_token_id` / `eot_token_id` / `padding_token_id` | `200006` (`<|content_model_end_sampling|>`) / `200006` / `199999` (`<|endoftext|>`) |
| `tokenizer.ggml.add_bos_token` / `add_eos_token` / `clean_spaces` | `false` / `false` / `false` |
| `tokenizer.chat_template` | 6,868 chars / 138 lines, Inkling block format (see §4) |
| `prism.hadamard.version` / `tied_output` | `1` / `false` |
| `prism.hadamard.block_size` | `256` (default; per-weight override in `weight_block_sizes`) |
| `prism.hadamard.transform` / `axis` / `sign_mode` | `normalized-sylvester-walsh-hadamard` / `input-last-dimension` / `explicit` |
| `prism.hadamard.sign_widths` / `sign_values` | `[1152,2304,3072]` / 6,528 ±1 values (1152+2304+3072) |
| `prism.hadamard.weight_names` / `weight_block_sizes` | 193 names / 193 sizes: 24x each `attn_q,k,v,gate,rel` + `attn_output` + `ffn_gate_up_exps` + `ffn_down_exps`, plus `output.weight` |
| `prism.hadamard.inverse_weight_names` | `['token_embd.weight']` |

Control/special tokens worth knowing: `<|message_user|>`=200000,
`<|message_model|>`=200001, `<|message_system|>`=200002,
`<|message_tool|>`=200003, `<|content_text|>`=200004,
`<|content_image|>`=200005, `<|content_model_end_sampling|>`=200006,
`<|content_thinking|>`=200008, `<|end_message|>`=200010,
`<|content_xml|>`=200024, `<|begin_of_text|>`=200028,
`<|content_invoke_tool_json|>`=200049, `<|content_invoke_tool_text|>`=200057.

## 3. Tensor inventory and quantization

704 tensors, 26,070,385,152 params (26.07 B), tensor bytes 6.177 GB (+ ~11.9 MB
header/merges; file 5.76 GiB). GGUF dims are `[ne0, ne1, ne2]`; `ne0` is the
matmul input width.

| type | count | bytes | where |
|---|---|---|---|
| F32 | 478 | 147.5 MB | norms, routers, `attn_*_clip`, `attn_rel_bias`, `*_conv*` (q/v/post/ffn; K/V conv for SWA), `attn_res_query`, `ffn_res_query`, `output_res_query`, `exp_probs_b.bias`, loop `*_ctrl_*`, `loop_msg_query` |
| BF16 | 32 | 3.8 MB | `attn_sink_proj` (2304x24) x24; full-layer `attn_k_conv_proj`/`attn_v_conv_proj` (2304x32) x8 |
| Q3_K | 146 | 674.8 MB | `token_embd` 199.0 MB, `output` 199.0 MB; per layer `attn_q` 3.04, `attn_k` 1.01, `attn_v` 1.01, `attn_output` 3.04, `attn_gate` 3.04, `attn_rel` 0.38 MB (6 x 24 = 144) |
| PTQ1_0 (type 143) | 48 | 5,350.9 MB | `ffn_gate_up_exps` 148.64 MB and `ffn_down_exps` 74.32 MB per layer (24 physical layers) |

Non-block tensors (5):
`token_embd.weight` (2304, 201024) Q3_K; `token_embd_norm.weight` (2304) F32;
`output.weight` (2304, 201024) Q3_K (separate, **not tied**); `output_norm.weight`
F32; `output_res_query.weight` (2304) F32.

Per-layer pattern (24 physical layers; all `.weight`):

- 24 layers: `ffn_res_query` [2304] F32; `attn_sink_proj` [2304,24] BF16;
  `attn_gate` [2304,3072]; `attn_k_conv` [4,1024] F32; `attn_q_clip` [128,24] F32;
  `attn_rel_clip` [16,24] F32; `attn_rel_bias` [16,1024] F32; `attn_v_conv`
  [4,1024] F32; `attn_k` [2304,1024]; `attn_output` [3072,2304]; `attn_q`
  [2304,3072]; `attn_rel` [2304,384]; `attn_v` [2304,1024]; `attn_post_conv`
  [4,2304] F32; `ffn_gate_up_exps` [2304,2304,128] PTQ1_0; `ffn_down_exps`
  [1152,2304,128] PTQ1_0; `exp_probs_b.bias` [128] F32; `ffn_gate_inp` [2304,128]
  F32; `ffn_norm` [2304] F32; `ffn_post_conv` [4,2304] F32.
- SWA layers (20): `attn_norm` [2304]; full layers (5,11,17,23): instead
  `attn_q_inp_norm`, `attn_k_inp_norm`, `attn_v_inp_norm` [2304] x3, plus
  `attn_k_conv_proj`/`attn_v_conv_proj` [2304,32] BF16 (+4 tensors).
- `attn_res_query`: layers 1..23 only (23 tensors); shape [2304] for SWA layers,
  [2304,3] for full layers (3 queries: q,k,v inputs).
- Loop core 6..17 only, 13 extra tensors per layer: `loop_msg_query` [2304,4];
  for each of `q,k,v,ffn`: `loop_{q,k,v,ffn}_ctrl_down` [4608,64],
  `_ctrl_gain` [64,2304], `_ctrl_forget` [64,2304] (all F32). 12 x 13 = 156 tensors.
- Counts: blk.0 = 21; blk.1-4 = 22; blk.5 = 26; blk.6-10 = 35; blk.11 = 39;
  blk.12-16 = 35; blk.17 = 39; blk.18-22 = 22; blk.23 = 26. Total 704.

### PTQ1_0 (type 143) — "ternary, group 128", 1.75 bits/param

From `tools/ref/ggml.h:263`, `tools/ref/ggml-common.h:314-320`,
`tools/ref/ggml-quants.c:2507-2605`:

- block = 128 weights, 28 bytes: `qs[24]` (24 bytes), `qh[2]` (2 bytes),
  `d` fp16 (2 bytes). 128 * 1.75 / 8 = 28.
- values are `{-1, 0, +1} * d`, `d = amax = max|x|` of the 128-group, stored as
  fp16. 5 trits are packed base-3 into one byte (`qs`), 4 trits into `qh`;
  quantizer uses `lround(x/d)+1` and ceiling division by 243; dequant does
  `xi = (q*3)>>8` then `(xi-1)*d` (staged 32/16/8 for the 24-byte `qs`).
- inference is memory-bound: 1.75 bpw vs Q3_K 3.4 bpw. In a GPU path, dequantize
  to fp16/fp32 in registers or dot against an fp32/f16 activation directly.

### `prism.hadamard` — Hadamard folding (CRITICAL for correct logits)

Semantics from `tools/ref/llama_model.cpp:2219-2555` and
`tools/ref/llama_graph.cpp:1842-1871, 2910-2926`:

- `W_f = W * D * H` where `D` is a ±1 diagonal vector (per input width) and `H`
  is the normalized Sylvester-Walsh-Hadamard block-diagonal matrix (block size
  per weight; `H*H = I`, `D*D = I`).
- Forward: every folded matmul reads `x' = H(D x)` instead of `x` (signs first,
  then H). `build_lora_mm`/`build_lora_mm_id` do this per weight; inputs are
  shared/cached by `(tensor, block_size)`.
- Embedding: `token_embd.weight` is **not** folded; it stores latent rows and the
  graph applies the inverse **after** lookup: `x = D(H z)` (H first, then signs).
- `output.weight` is folded normally (not tied; `tied_output=false`).
- This model's per-weight block sizes (`prism.hadamard.weight_block_sizes`):
  `attn_q`, `attn_k`, `attn_v`, `attn_gate`, `attn_rel`, `ffn_gate_up_exps`,
  `output` = **256** (input 2304); `attn_output` = **1024** (input 3072);
  `ffn_down_exps` = **32** (input 1152); sign vectors: 2304, 3072, 1152.
- Folded set = the 8 tensors above per layer (193 = 24x8 + output). Note
  `attn_rel` is folded here; b8d32's `is_foldable_weight`
  (`tools/ref/llama_model.cpp:2320-2345`) does not list it, and b8d32's prism
  whitelist (`:2303-2316`) does not list `inkling2_loop`, and it ignores
  `weight_block_sizes` (would fail `1152 % 256`). So **the model needs a newer
  llama.cpp than both the pinned b8d32 source and the local Dec-11 build**.

## 4. Architecture (reference semantics)

Reference: `llama.cpp@b8d32bd` `src/models/inkling2.cpp` and
`src/models/inkling2-loop.cpp` (fetched from
`https://raw.githubusercontent.com/ggml-org/llama.cpp/b8d32bd.../src/models/...`;
local dumps of the same commit are `tools/ref/llama_model.cpp`,
`llama_graph.cpp`, `llama_hparams.*`, `llama-vocab.cpp`; the SHA-256 of fetched
`src/llama-model.cpp` equals `tools/ref/llama_model.cpp`).

### 4.1 Loop structure (`inkling2-loop.cpp:3-24, 72-125`)

- Physical layers 0..23. Prelude 0..5 runs once. Core 6..17 runs **3 passes**.
  Postlude 18..23 runs once. Cache slots = 24 + (3-1)*(18-6) = **48**
  (`n_slot = n_phys + (n_passes-1)*(core_end-core_start)`), `layer_phys(il)` maps
  extra slots back to physical layers 6..17.
- Pass 0 core: normal `build_layer(il, ip, cur, blocks)`.
  Passes 1..2: each core layer receives `mix(bank, bank_out, loop_msg_query)` as a
  cross-pass message and applies per-control `control()` to its q/k/v/ffn inputs;
  each pass starts again from the prelude output; the `blocks` depth-residual
  bank is reset per pass (`bank` = previous pass's blocks after the first core
  block plus its output).
- Physical weights are shared across slots; each slot has its own KV + conv state
  (`post_arch_tensors`: `layers[il] = layers[layer_phys(il)]`).

### 4.2 Layer (`inkling2.cpp:298-445`)

Inputs and norms:

- `inpSA = cur`. Attention inputs `inputs[0..2]`: if `attn_res_query` exists
  (il>0), `mixed = mix(blocks, cur, attn_res_query)` (depth attention over the
  previous block outputs + cur, see 4.3), then SWA takes query 0 for all 3
  inputs; full layers take queries 0/1/2. Then loop `control()` on each input.
- SWA layer: all three inputs normalized by `attn_norm` (RMSNorm). Full layer:
  `attn_q_inp_norm`, `attn_k_inp_norm`, `attn_v_inp_norm` separately.

Attention:

- `Q = Wq * in0`; `K = convolve(Wk * in1, attn_k_conv, dynamic = full ? W_k_conv_proj*in1 : none)`:
  `V = convolve(Wv * in2, attn_v_conv, dynamic = full ? W_v_conv_proj*in2 : none)`;
  `R = W_rel * in0` -> reshape `[n_rel=16, n_head, n_tokens]`.
- `Q = clip(Q, q_clip[head, 128], qk_clip)`; `K = clip(K, none, qk_clip)`;
  `V = rms_norm(V, eps)`; `R = clip(R, rel_clip[head, 16], relative_clip)`.
  `clip(x, s, t) = t * x / max(|x|, t)` after optional per-channel multiply `s`
  (channel = 128 dim for Q, 16 rel dims for R); i.e. L2 norm clamped to `t`.
- Full layers only: `Q *= tau`, `R *= tau`, with
  `tau = 1 + alpha * ln(max(1, (pos+1)/floor))` (`alpha=0.1`, `floor=8192`);
  tau=1 for pos < 8192 (long-context log scaling).
- `sinks = W_sink * in0` reshaped `[1, n_head, n_tokens]`.
- Relative bias: `bias = W_mul_mat(pad(attn_rel_bias,0,1,0,0) [16,1025], R)`
  -> `[1025, n_head, n_tokens]`; `bias -= sinks`; then call `build_attn` with
  `sinks = zero`. Row `1024` of the padded table is zero.
  Per `llama-kv-cache.cpp:2145-2158`, the bias index for a (query,key) pair is
  `distance if 0 <= distance < extent else extent` (extent = 1024; SWA window and
  full-layer relative extent are both 1024), so distances >= 1024 use the zero
  row (no relative bias), masked/empty positions also map to it.
  With `bias -= sink` and a zero sink in softmax, the denominator adds 1 and the
  sink logit is 0: `p_i = exp(s_i - t) / (1 + sum exp(s_j - t))`, equivalent to
  `exp(s_i)/(exp(t)+sum exp(s_j))`. No forked softmax kernel needed if you add 1
  to the denominator and subtract sink t from all logits.
- `build_attn(inp, ..., Q, K, V, bias, sinks, 1/sqrt(128), il)` with
  `inp = build_inp_mem_hybrid_iswa_rel(relative_extent=1024, swa=1024)`:
  hybrid ISWA KV (full-attn base cache + SWA cache), relative bias indices per
  layer type.
- Output gate: `attn = attn * sigmoid(W_gate * in0)`; then
  `convolve(Wo * attn, attn_post_conv, none, state, history, offset=2*kv_dim)`.

Residual and FFN:

- If `ip % 6 == 0` (first layer of an attn-res block): `blocks.push(inpSA)`;
  else `cur = inpSA + attn_out` (plain residual).
- FFN: `ffn_inp = cur`; `cur = mix(blocks, cur, ffn_res_query)` (or loop
  `control(cur, msg, FFN)`); `rms_norm(ffn_norm)`; MoE; then
  `cur = convolve(cur, ffn_post_conv, none, ..., offset=2*kv_dim + hidden)`;
  `cur = ffn_inp + cur`.

Short convolution (`inkling2.cpp:210-261`): causal depthwise-ish conv of width 4
over channels, `out = (cur + ssm_conv(x, weight)) / sqrt(2*4+1)` (or
`sqrt(4+1)` without dynamic taps; full-layer K/V pass a per-head dynamic tap
`W_conv_proj * input`, normalized per feature group); last 3 inputs live in
recurrent state at channel offsets: 0 (K), `kv_dim` (V), `2*kv_dim`
(attn_post), `2*kv_dim+hidden` (ffn_post); `n_sconv_channels =
2*kv_dim + 2*hidden = 6656`.

MoE (`build_moe_ffn`): 128 experts, top-8, **sigmoid** gating
(`LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`) with `exp_probs_b.bias`; weights
normalized (`eps 1e-20`) and scaled by `expert_weights_scale = 8.0`; activation
**SiTU**: `situ(g,u) = beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb)` with
`beta=4`, `lb=25` (`llama_graph.cpp:2709-2722`). `ffn_gate_up_exps` packs
gate|up for each expert `[2304, 2304, 128]`; `ffn_down_exps` `[1152, 2304, 128]`.
Router logits are F32 `ffn_gate_inp` [2304,128].

### 4.3 Depth residual mixing (`mix`, `inkling2.cpp:191-208`)

`mix(blocks, cur, query)` = softmax attention over the depth: states =
`[rms_norm(blocks.back()), ..., rms_norm(blocks[0]), rms_norm(cur)]` (dim
`n_embd`), queries = the learned `*_res_query` rows; scores =
`states^T queries / sqrt(2304)`; out = `scores^T states`. `attn_res_query` is 1
query for SWA, 3 for full (q/k/v inputs) and for `ffn_res_query`; `output` uses
`output_res_query`. Blocks accumulate per `attn_res.block_size=6` (at most 4
blocks in the final layer; within loop passes per-pass banks).

### 4.4 Input embedding and output (`inkling2.cpp:275-296, 447-476`)

- `cur = token_embd[tokens]` (padded 201024 rows), inverse Hadamard `D(H z)`
  (see §3), then `rms_norm(token_embd_norm)` only for token inputs (not image
  embeddings).
- Output: `mix(blocks, cur, output_res_query)`, `rms_norm(output_norm)`,
  `output.weight` head (Q3_K, padded 201024), final `30*tanh(x/30)` logit
  softcap, then slice logits to `vocab_size_unpadded = 200058`.

### 4.5 Tokenizer / chat

- GPT-2 byte-level BPE. `pre = "inkling2"` maps in llama.cpp to
  `LLAMA_VOCAB_PRE_TYPE_GPT4O` (same regex as `llama4`) **plus
  `ignore_merges = true`** and `special_bos_id = NULL`, `clean_spaces=false`
  (`tools/ref/llama-vocab.cpp:2722-2729`; `ignore_merges` fallback at
  `:773-774`: if the pre-tokenized word is exactly a vocab token, emit it
  directly, else run BPE merges). `add_bos_token=false`, no BOS key. eos/eot =
  200006 (`<|content_model_end_sampling|>`).
- Chat template (6,868 chars): emits per message
  `<|message_{role}|><|content_text|>...<|end_message|>`; assistant history uses
  `<|content_thinking|>`, `<|content_text|>`, `<|content_model_end_sampling|>`;
  tool declarations go in a system block with `<|content_xml|>` + JSON; tool
  calls use `<|message_model|>NAME<|content_invoke_tool_json|>{"name":...,...}<|end_message|>`;
  reasoning effort default 0.9 is emitted as an extra
  `<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>`
  block before the first non-system message; the template does **not** use
  `add_generation_prompt` (no trailing assistant header; the assistant turn is a
  list of `<|message_model|><|content_*|>...<|end_message|>` blocks, ended by
  eos 200006 — see `common/parsers/inkling.cpp:70-104` in b8d32, which also
  defines the response/tool PEG parser).

## 5. inferdna2 support today vs gaps

Evidence base: `docs/STRETCH_STATUS.md`, `docs/ARCHITECTURE.md`,
`docs/ENGINE_FLOW.md`, `crates/*`, and the prebuilt `target/release/inferdna2.exe`.

### 5.1 Hard blockers observed

1. **Loader**: `.\target\release\inferdna2.exe gguf S:\qwen4\femto-mini-1.0_26B.gguf`
   exits 1: `tensor 'blk.0.ffn_gate_up_exps.weight': quant type 143 (PTQ1_0) size
   is not implemented yet`. `GgmlType::PTQ1_0 = 143` is enumerated
   (`crates/inf-gguf/src/lib.rs:58,100,143`) but `block_layout()`
   (`:148-180`) has no arm; the size error is raised at `:531-534`.
2. **Config/arch**: `ModelConfig::from_meta` rejects anything not
   qwen3*/qwen35*/ernie4_5-moe/qwen4exp/muse-glimmer
   (`crates/inferdna2-model/src/lib.rs:154-166`). `flow`/`info`/`run`/`serve`
   all call this first, so `inferdna2 flow` also fails.
3. **Tokenizer**: `pre` whitelist is qwen2/qwen3/qwen35/qwen4/llama4
   (`crates/inferdna2-tokenizer/src/lib.rs:111-118`); `"inkling2"` is rejected
   at `Tokenizer::from_gguf` (before any runner). No `ignore_merges` path.
4. **Session dispatch** only knows the supported archs
   (`crates/inferdna2-serve/src/session.rs:491-505, 660-706`;
   `Runner` at `crates/inferdna2-engine/src/runner.rs:44-58`).

### 5.2 Reusable pieces that exist

- **Q3_K**: fully supported — `block_layout` (`inf-gguf:165`), CPU dequant
  (`inf-gguf:1004,1038,1372`), GPU kernels/shaders (`gemv_*`, `gemm_*`,
  `dequant_row_*`), Q3_K MoE staging/grouped paths in qwen35moe (e.g.
  `crates/inferdna2-engine/src/qwen35moe.rs:609,2040`). All 146 Q3_K tensors are
  covered. F32/BF16 are covered.
- **MoE infrastructure**: expert LRU cache, host arena/import, GPU-decided MoE,
  grouped GEMM, slot model — `crates/inferdna2-engine/src/moe.rs`,
  `qwen35moe.rs`, `qwen4_gpu.rs`; 128-expert top-8 has precedent
  (`moe.rs:263` topk softmax; `moe.rs:295-337` bias variant; `qwen4exp.rs:1002`
  softmax rows; `STRETCH_STATUS.md` round 106 GPU-decided MoE). **But** routing
  here is sigmoid (not softmax), with `exp_probs_b` bias + route scale 8; no
  sigmoid router or route scale exists in the shared MoE paths yet (checked
  `moe.rs`, `qwen35moe.rs`, `qwen4exp.rs`; qwen4 is softmax too).
- **MoE activation**: inferdna2 has SiLU/SwiGLU and qwen4 shared gates; **SiTU is
  new** (`g*tanh(g/beta)*sigmoid(g)` x `u*tanh(u/lb)`), small op but new on CPU
  and GPU.
- **SWA/hybrid attention**: Muse has causal GQA SWA + NORM RoPE and CPU/GPU
  attention (`muse_cpu.rs`, `muse_gpu.rs`); qwen35/qwen4 have GQA attention and
  KV caches. **Not present**: relative-position bias table + per-head `R`
  projection, per-query sink, qk L2 clip with learned per-channel scales,
  sigmoid attention output gate, log-scaled tau, full/SWA mix with 48 cache
  slots. No RoPE here at all.
- **Short convolutions**: GDN conv/delta exists (`qwen35moe.rs`, `qwen4exp.rs`
  `q35_conv`/`q4_gnorm`; conv4 state), a good base for the 4-tap causal conv
  with K/V/post/FFN offsets and dynamic per-head taps, but the Inkling graph is
  different (no delta rule; dynamic taps for full layers).
- **Deep residual mixing**: mHC in qwen4 is more complex but different; the
  depth-attention `mix` (softmax over block states with learned queries) is new.
- **Loop passes + control MLPs**: **completely new**; nothing like it exists
  (`qwen4exp` has MTP nextn, not a looped core).
- **Hadamard folding**: **nothing** in inferdna2; not in `inf-gguf` (metadata can
  be read generically) nor the engine.
- **PTQ1_0**: enumerated but no size/dequant/GPU kernel. Reuse pattern: copy the
  Q3_K/simple-quant path; ternary block is much simpler than IQ.
- **Head/softcap**: Muse has logit scale + tanh softcap (`muse_cpu.rs`); final
  softcap 30 is similar; vocab unpadding 201024->200058 is new (Qwen4 has PLE
  padding but not logit slicing).
- **Chat/serve**: Jinja rendering via minijinja with `raise_exception`,
  `strftime_now`, `.get()` rewrites, `{% generation %}` stripping
  (`tokenizer/lib.rs:559-711`). For Inkling:
  - template context has only `messages{role,content}`, `tools=[]`, `enable_thinking`
    (`:684-691`); Inkling uses `reasoning_effort` (default 0.9), `tools`, and
    message fields (`name`, `reasoning_content`, `tool_calls`, content parts)
    — `reasoning_effort` is undefined -> default 0.9 (works but cannot be
    controlled; `enable_thinking=false` is ignored by the template).
  - Tool branches use `tojson(sort_keys=true, separators=(",", ":"))`. The
    project's `minijinja 2.24.0` `tojson` accepts only `indent` and calls
    `args.assert_all_used()` (`.../minijinja-2.24.0/src/filters.rs:1136-1145`),
    so any tool-call render fails. `dictsort(case_sensitive=true)` and
    `namespace`/`mapping` are supported. Rewrite `tojson(sort_keys=true,
    separators=...)` (e.g. strip kwargs; serde maps are ordered/sortable) before
    tools can be used.
  - No Inkling response/tool parser: the model emits structural tokens
    (`<|message_model|>`, `<|content_thinking|>`, `<|content_invoke_tool_json|>`,
    etc.); `serve/session.rs` currently assumes per-arch text extraction. Plain
    chat would leak markers unless a parser is added (cf. `common/parsers/inkling.cpp`).

### 5.3 Gap summary

| feature | status in inferdna2 | notes |
|---|---|---|
| GGUF `inkling2_loop` + config (per-layer arrays, loop, prism, sitU, rel) | missing | new `Inkling2Config`; `head_count`/`head_count_kv` are arrays, current code reads scalars (`model/lib.rs:183-184`) |
| PTQ1_0 load/dequant | missing (name only) | 28-byte block; add `(128,28)` + dequant; trivial |
| prism Hadamard (per-weight blocks, signs, inverse embedding, attn_rel) | missing | must be exact or logits are garbage |
| tokenizer `inkling2` pre + ignore_merges + no BOS | missing | GPT4O regex exists as `LLAMA4_PRETOKENIZER` (`:29-36`) |
| chat template context/tools + response parser | partial | template mostly renders for plain chat; tools fail on `tojson` kwargs; no parser |
| attention: rel-bias + sink + qk-clip + gate + log-tau, full/SWA | missing | deepest new kernel work |
| shortconv (K/V/attn_post/ffn_post, dynamic taps) | primitive only (GDN conv) | reuse `q35_conv` idea |
| depth residual mix | missing | small matmul/softmax over depth |
| loop passes + control MLPs | missing | scheduling + state slots |
| MoE: sigmoid routing + bias + route scale + SiTU + PTQ1_0 experts | partial | cache/grouped infra reusable; router/activation/new type new |
| 48-slot hybrid KV/conv state + snapshots | missing | 40 SWA + 8 full slots |
| mmproj (`inkling2v`) | missing | text-only run can ignore; Muse vision is unrelated |

## 6. Feasibility verdict and effort

**Verdict: feasible, but a real bring-up, not a quick port.** Nothing about the
model is infeasible on this hardware; inferdna2's existing MoE cache/grouped
infrastructure, Q3_K paths, GDN conv primitive, SWA attention and Muse softcap
cover maybe 30-40% of the plumbing. The rest is a new vertical (like qwen4exp's
`qwen4exp.rs` + `qwen4_gpu.rs` + `q4_*` kernels, but with a smaller model).

### Effort estimate (one engineer familiar with the codebase)

| stage | work | estimate |
|---|---|---|
| 0. Oracle + exactness plan | obtain a llama.cpp build that reads type 143 + inkling2_loop + per-weight prism blocks (b8d32 is close but rejects `attn_rel` folding and `weight_block_sizes`; local Dec-11 `S:\qwen4\llama` rejects type 143). Build a scratch oracle outside the repo / check HF transformers `Inkling2Loop` path. | 0.5-1.5 d |
| 1. Loader + config | `block_layout` + `dequantize_row` for PTQ1_0; hadamard metadata struct/validation; `Inkling2Config` (arrays, swa pattern, rel, conv, loop, sitU, vocab pad, prism); arch gate + `flow`/`gguf` support; golden tests | 1.5-2.5 d |
| 2. Tokenizer | `inkling2` pre (GPT4O + `ignore_merges` + no BOS); encode/decode parity on probes; chat context (`reasoning_effort`, tools, parts) + `tojson` rewrites; Inkling response/tool parser | 1.5-3 d |
| 3. CPU reference forward | new `inkling2_cpu.rs`: embedding inverse Hadamard, depth mix, attention (bias/sink/clip/gate/tau), shortconv, MoE PTQ1_0 + sigmoid + SiTU + route scale, loop/control, output mix + softcap; state for 48 slots; small synthetic-config tests + full-model parity | 4-6 d |
| 4. Vulkan path | PTQ1_0 GEMV/GEMM (fused dequant-dot; 1.75 bpw is memory-bound), Hadamard input transform (block 32/256/1024; FWHT in shared memory or precomputed H), relative-bias/sink/gate attention kernel (extend `attn_decode`/`attn_prefill` or new), conv kernels, depth-mix + control small GEMMs, loop scheduling, expert cache/arena (reuse Qwen4 MoE cache + GPU-decided MoE; PTQ1_0 slot copies), 48-slot SWA/full KV | 10-18 d |
| 5. Serve/CLI/state | Runner variant, Session open/dispatch, stop/eos + response parsing, snapshots/prefix cache, bench/profile; parity + perf pass | 3-5 d |
| **total** | | **~5-9 d to validated CPU reference; ~4-8 weeks to a good GPU path** |

Risk multipliers: exact Hadamard/sign/block-size handling (a wrong inverse or
block order silently produces fluent-ish garbage; verify against oracle on
layer-0 outputs), relative-bias index rule, loop bank/control ordering, and no
local oracle initially.

### Memory fit (RX 6600M 8 GB + 96 GB host RAM)

- File/weights 5.76 GiB. **Dense resident VRAM**: non-expert weights ~428 MB
  (Q3_K attention 277 MB + F32 147 MB + BF16 4 MB) + `output.weight` 199 MB if
  resident = **~0.63 GB**; `token_embd` (199 MB) can stay host/mmap (one row per
  token, 9 KiB) or be resident for simplicity.
- **Experts**: 1.742 MB per (expert, physical layer); 3072 total = 5.10 GiB.
  With ~4.5-5.5 GiB of VRAM for the expert cache after dense+KV+buffers/desktop:
  **~90-110 slots/layer resident (70-86%)**. Qwen4's 90 slots/8 GB is the
  precedent; this model's expert granularity is finer (1.742 MB vs Qwen4's
  larger slots), so 100-110 slots/layer is plausible in a quiet window.
  Top-8 routed: 192 expert uses/token x 1.742 MB = **334 MB active expert reads
  per token** worst case; at ~30% misses ~100 MB/token over PCIe (~6.5 GB/s ->
  ~15 ms/token); hits from VRAM. Dense read per token: 48 layer visits x ~12.8 MB
  = ~612 MB + 199 MB head; VRAM BW ~100-130 GB/s -> ~7-9 ms. So decode is
  plausibly **~25-40 ms/token (25-40 tok/s)** once the GPU path is efficient —
  similar to Qwen4's 33 ms/token — but only after the bring-up.
- **KV**: 48 cache slots = 40 SWA + 8 full-attention slots (4 physical full
  layers 5/11/17/23 + 4 loop repeats of 11/17). f16 K+V = 4 KiB/token/slot.
  - SWA: 40 x 1024 x 4 KiB = 160 MiB.
  - Full: 8 x ctx x 4 KiB: 4K -> 128 MiB, 8K -> 256 MiB, 16K -> 512 MiB,
    32K -> 1 GiB, 64K -> 2 GiB, 1M -> ~32 GiB (impossible on 8 GB).
  - Conv state: 6656 channels x 3 taps x f32 x 48 slots ~= 3.8 MiB.
  - Total KV: **~288 MiB @4K, ~416 MiB @8K, ~672 MiB @16K** (f16; q8/q4 KV not
    implemented for this arch and would need extra work). `--ctx 4096..8192` is
    the comfortable range on 8 GB; 16K is tight but maybe possible with a
    smaller expert cache; the advertised 1M context is not runnable here (full
    layers are not SWA-bounded).
- **Host RAM**: 96 GB is ample — 5.76 GB weights + expert arena (5.35 GB) + page
  cache; CPU-only fallback is feasible at a few tok/s (active weights ~1.15 GB
  read/token + ~5 GFLOPs, ~1.6B routed + 0.6B attention + 0.46B head active).

## 7. Recommended next step / prototype plan

Do **not** start with GPU kernels. First make the model loadable and inspectable,
then get a CPU reference exact against an oracle; GPU only after logits/greedy
ids match.

0. **Secure an oracle before writing kernels** (highest risk). Try:
   - a newer `llama.cpp` than the pinned b8d32 commit (check whether upstream
     added `prism.hadamard.weight_block_sizes` + `inkling2_loop`/`attn_rel` to
     `is_foldable_weight`), built in a scratch dir; or
   - the model publisher's runtime / HF `transformers` (`model_type:
     inkling2_loop`, see `conversion/inkling2.py`); or
   - S:\strata's Inkling runtime (it already supports "Inkling 2 Mini";
     `S:\strata\control\tools\inkling_tokenizer.py`, `inkling_family.py`).
   Record token ids + logits for one short prompt (`"The capital of France is"`)
   and tokenizer probes. If no oracle is obtainable, budget a day to patch a
   scratch llama.cpp (b8d32 + accept `weight_block_sizes` + add `attn_rel`/
   `inkling2_loop` to prism, or fetch the model's converter version).
1. **Loader/config/tokenizer smoke (1-2 days, low risk, useful either way)**:
   - `crates/inf-gguf/src/lib.rs`: `PTQ1_0 => (128, 28)` in `block_layout`;
     `dequant_q3_k`-style `dequant_ptq1_0`; golden test from raw 28-byte block.
   - `crates/inferdna2-model/src/lib.rs`: add `inkling2_loop` branch +
     `Inkling2Config` (per-layer head arrays, swa pattern, rel/conv/loop/sitU,
     vocab padded/unpadded, prism map). Keep the generic `ModelConfig` fields
     populated (n_layers=24 physical; expose `n_cache_slots=48` separately).
   - `crates/inferdna2-tokenizer/src/lib.rs`: accept `pre=="inkling2"` ->
     `LLAMA4_PRETOKENIZER` + `ignore_merges` flag + no BOS; add template context
     `reasoning_effort` and tool-arg `tojson` rewrite.
   - After this, `inferdna2 gguf` / `info` / `flow` should work and `flow` gives
     the gap list automatically.
2. **CPU reference (the real bring-up, 4-6 days)**:
   - New `crates/inferdna2-engine/src/inkling2_cpu.rs` (keep qwen4 untouched).
     Suggested order: embedding inverse-Hadamard -> depth mix -> relative-bias/
     sink/clip/gate attention (f32, no SWA first / full layers only) -> shortconv
     -> MoE (PTQ1_0 dequant rows + sigmoid + SiTU + route scale) -> loop passes
     + control -> output mix/softcap/unpad.
   - Unit tests with a tiny synthetic GGUF (e.g. 2 blocks, 4 heads, 8 experts)
     and hand-checkable Hadamard/sign/block-size cases; then the real 26B on CPU
     and compare greedy ids/logits against the oracle (CPU-only, one short
     prompt; ~1.2 GB active weights/token).
   - Reuse `inferdna2-engine` helpers: `dequant_q3_k`, `q35_conv` pattern,
     `topk`/bias logic (add sigmoid variant), `muse` softcap, tokenizer.
3. **Vulkan path (10-18 days)**:
   - PTQ1_0 GEMV/GEMM: 28-byte blocks; decode 5 trits/byte or precompute dequant
     tables; dot in f16/f32; can stage/arena like Qwen4 experts. Expect
     memory-bound, target 120+ GB/s.
   - Hadamard input transform: block 256 (2304), 1024 (3072), 32 (1152); FWHT
     per block (or precomputed H for the 1024 case); fold signs; apply per
     folded matmul input (cache shared transforms); inverse on embedding row.
   - Attention: extend `attn_decode`/`attn_prefill` (or a new `inkling_attn`)
     to add relative bias indexed by distance (clamped at 1024), per-head sink
     subtraction + +1 denominator, qk L2 clip, V rmsnorm, sigmoid output gate,
     tau for full layers; hybrid KV (full base + SWA ring), 48 slots.
   - Reuse/port conv, depth-mix (tiny), control MLPs; loop schedule; MoE
     camera: Qwen4's GPU-decided MoE + expert cache + arena, adapted to 128
     experts x 24 layers with 1.742 MB slots.
4. **Serve/CLI (3-5 days)**: `Runner::Inkling2`, `Session::open` branch, stop at
   eos 200006, Inkling block parser for thinking/text/tool calls (or at minimum
   strip markers for chat), snapshots/prefix reuse if needed, bench.
5. **Perf pass** after parity: measure cached vs miss DMA, tune slots
   (90->110), fuse gate/up/SiTU and PTQ1_0 experts, deferred submit like Qwen4.

## 8. Open questions / caveats

- Exact oracle version: b8d32 has the architecture code and PTQ1_0, but **not**
  the `attn_rel`/per-weight-block prism handling this GGUF needs; the local
  `S:\qwen4\llama` build is older (no type 143). Confirm the intended reference
  before investing in kernels.
- `prism.hadamard.weight_block_sizes` semantics are inferred from the metadata
  and the general fold rule: for `ffn_down_exps` block 32 is the only value that
  divides 1152; `attn_output` 1024 divides 3072; everything else 256. The
  b8d32 loader would use 256 for all and fail. Treat the per-weight map as
  authoritative.
- `general.file_type=32` is inconsistent with the tensors (looks like a
  converter default); ignore it and derive quant from tensor types.
- The `attn_rel_bias`/sink formulation is subtle; re-derive against the oracle
  with a small test before trusting a fast kernel. The exact ordering
  (`bias - sink`, zero sink in softmax, padded row 1024, `dist>=extent ->
  1024`) is from `inkling2.cpp:374-393` and `llama-kv-cache.cpp:2145-2158`.
- Vision (`mmproj-femto-mini...`, `inkling2v` projector, patch 20 / merge 2) is
  an independent subsystem; ignore for a text bring-up, and do not reuse Muse's
  clip/mmproj path.
- `--ctx` above 32K is not practical on 8 GB due to 8 non-SWA full KV slots
  (the 1M `context_length` is a training/advertised value).

## Appendix — files/code references used

- Model: `S:\qwen4\femto-mini-1.0_26B.gguf`; `S:\qwen4\mmproj-femto-mini-1.0_26B-Q8_0.gguf`.
- Local raw dumps: `tools/ref/ggml.h:263`, `tools/ref/ggml-common.h:314-320`,
  `tools/ref/ggml-quants.c:2507-2605`, `tools/ref/llama_model.cpp:2219-2555`,
  `tools/ref/llama_graph.cpp:1842-1871, 2910-2926, 2709-2722, 4545-4611`,
  `tools/ref/llama-vocab.cpp:773-774, 2722-2729`,
  `tools/ref/llama_tree.json` (repo tree @ b8d32bd).
- Remote reference @ b8d32bd: `src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp`,
  `conversion/inkling2.py`, `src/llama-model.cpp`, `src/llama-kv-cache.cpp`,
  `common/parsers/inkling.cpp`, `common/chat.cpp`.
- inferdna2: `crates/inf-gguf/src/lib.rs:58,100,143,148-180,531-534,1004,1038,1372`;
  `crates/inferdna2-model/src/lib.rs:109,154-166,183-184,223-230`;
  `crates/inferdna2-tokenizer/src/lib.rs:29-36,101-118,241-248,559-711`;
  `crates/inferdna2-engine/src/runner.rs:44-58`;
  `crates/inferdna2-serve/src/session.rs:491-505,660-706`;
  `crates/inferdna2-engine/src/moe.rs:263-337`;
  `crates/inferdna2-engine/src/qwen4exp.rs:1002`;
  `crates/inferdna2-engine/src/qwen35moe.rs:609,2040`;
  `docs/STRETCH_STATUS.md` (§2, §7), `docs/PRIOR_ART.md:170`,
  `tools/ref/r75_dflash_asset.md:116`.
