### 2.59 Round 55: qwen4exp PLE GPU pipeline + real Q8_0 table gather

**Goal.** Round 54 gave the PLE CPU reference. Complete the PLE GPU path (BF16
key/value, grouped norms, gate, gated-value norm, dilated conv + history +
residual add) and prove it against that reference at the real geometry, and
add the real-model table gather (Q8_0 `per_layer_token_embd.weight`, 20.75 GiB
in shard 2) so hash rows become actual embeddings.

**What landed.**
- **Three new kernels** (`crates/inferdna2-kernels`, shaders):
  - `ple_gate` (K,Q,G; local 256 WG per stream; push hidden,hc,inv_sqrt):
    per-stream dot of normalized key/query, tree reduction, signed-sqrt
    sigmoid gate.
  - `ple_norm_gated` (VALUE,GATE,GAMMA,OUT; WG per stream; push hidden,hc,eps):
    gated value `value*gate` grouped RMSNorm with `ple_norm_conv` gamma.
  - `ple_conv_add` (NORM,HIST(in-out),W(bf16 bytes),VALUE,GATE,HIDDEN(in-out);
    push hidden,hc,kern,ngram,hist_len; 256-thread flat): depthwise causal conv
    kernel 4 dilated by 3 reading BF16 conv weights, SiLU, oldest→newest
    history shift, `hidden[c] += value[c%hidden]*gate[c/hidden] + SiLU(conv)`.
- **Reused kernels**: `gemv_bf16` for BF16 `ple_key` [8192,2048] / `ple_value`
  [2048,2048]; `mhc_norm` for the grouped RMSNorms of key and query (same
  per-stream gamma layout [hc*hidden]).
- **Shader pitfall fixed**: push-constant member names must not collide with
  SSBO instance names (`hidden`, `hist` → `hidden_dim`, `hist_len`).
- **CPU table gather** `ple_embedding(g, rows)`: reads `per_layer_token_embd.
  weight` rows via `GgufSet::tensor_bytes` (block-layout row size; 136 B for
  Q8_0 [128,...]), dequantizes with `dequantize_row`, applies optional F32
  `per_layer_token_embd.scale` if present (absent in the real model).
- **Real-model smoke**: `qwen4exp_ple_sample` + `inferdna2 q4 <model>
  --ple-sample`: tokens [11751,13,198,32,13], eos 248044, 16 heads → hashed
  rows all within [0,160003584); last token (13) rows `[3286719, 12386538,
  22045353, 31796564, 41553841, 54860751, 61162821, 74244853, 88881907,
  99927464, 103071944, 114123183, 122193541, 137285169, 149603867,
  156010307]`; gathers 16 rows → 2048 f32, min -0.9883 max 1.0862 mean 0.0037
  l2 14.123.
- `inferdna2 q4` plan wording updated: PLE hash + table gather + GPU kernels
  implemented; missing now QSA indexer/key pool, GDN, grouped/batched MoE,
  MTP block, engine wiring.

**Tests.**
- `ple_gpu_pipeline_matches_cpu_reference` (engine qwen4exp): real geometry
  hc=4, hidden=2048, emb=2048, kern=4, ngram=3 (hist 9); synthetic BF16-encoded
  key/value/conv weights; GPU 7-stage pipeline vs CPU `dequantize_row(BF16)` +
  `ple_layer`. Result: **max hidden diff 2.74e-6, max history diff 6.23e-6**
  (tolerance 1e-4·(1+|v|)).
- `ple_embedding` exercised on the real 2-shard model via `--ple-sample`.
- `cargo build --release` clean; `cargo test --workspace` passes: engine **14**
  (qwen4exp 9: 5 GPU + 4 CPU), gguf 7, model 1, serve 4, tokenizer 1.
- `inferdna2 q4 --ple-sample` exit 0; plan roles unchanged 912/912, 0 missing;
  dense `--spec off` 8-gen ids unchanged.

**Measured qwen35moe baseline (for the next round; no code change yet).**
`Cyber-Tiel 35B-A3B MTP`, p2 54-token prompt, 16-gen, default ctx: prompt
**4193.3 ms (12.9 tok/s)**, gen 1718.2 ms (9.3 tok/s, 107.4 ms/step), ids
[561,3841,...] same as dense; resident 2036.0 MiB, expert cache 4078.1 MiB
(87 slots/layer × 40), 1.17 MiB/expert; first token pos=0 239 ms with 320/320
expert misses, pos=1 230.8 ms (26 hits/294 misses), cache hit 51% by pos 10,
79% by pos 50. Prefill is dominated by expert misses + per-token sequential
projections → grouped prefill / batched MoE verify is the high-value next step.

**Honest status / next.** qwen4exp PLE now has CPU reference, GPU kernels and
real table gather, but still no qwen4exp forward engine. Remaining: QSA
indexer/key pool, GDN, grouped MoE, MTP, engine wiring. Also open: qwen35moe
grouped prefill / batched MoE verify (baseline measured above); snapshot/memory
tuning.

'''
