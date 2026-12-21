### 2.58 Round 54: qwen4exp PLE CPU reference (n-gram hash rows, full PLE layer, dilated conv history)

**Goal.** PLE (per-layer n-gram hash embeddings) is qwen4exp's remaining
special input path: layer 1 injects a gated, conv-filtered n-gram embedding into
every mHC stream before the block. Port the reference `qwen4exp_ple_rows_of` +
`build_ple` math as a tested CPU reference, including row-id hashing, EOS-cut
window rules, grouped norms, gate, depthwise dilated conv with history, and
the residual add.

**What landed** (`qwen4exp.rs`, exported from the engine crate):
- **`ple_rows`**: for n = 2..=ngram, `mixed = (ctx[0]*m[0]) ^ ... ^
  (ctx[n-1]*m[n-1])` with u64 wrapping multiply; for each of
  `heads_per_ngram` heads at `h = (n-2)*per + g`, `row = mixed % vocab[h] +
  offset[h]` (qwen4exp: ngram 3 × 8 = 16 heads; U64 multipliers from round 50).
- **`ple_rows_for_tokens(tokens, eos, &Qwen4Config)`**: standalone-sequence
  context rule — missing predecessor before sequence start reads as EOS, an
  EOS predecessor cuts its older window, the token's own EOS does not cut its
  own context.
- **`ple_layer` + `PleWeights` + `PleShape`**: key `[hc*hidden, emb_dim]` and
  value `[hidden, emb_dim]` (real: BF16 [8192,2048] / [2048,2048]); grouped
  RMSNorm per stream (`ple_norm_key` on key, `ple_norm_query` on the residual
  streams, gamma `[hc*hidden]`); per-stream `s = key·query / sqrt(hidden)`;
  `gate = sigmoid(sign(s) * sqrt(max(|s|,1e-6)))`; value broadcast × gate;
  grouped RMSNorm with `ple_norm_conv`; depthwise causal conv with kernel 4,
  dilation = ngram 3 (history length (K-1)·dil = 9 per channel stored
  oldest→newest, updated in place); SiLU; `hidden[s][i] += gated + conv_out`.
- `inferdna2 q4` plan updated: PLE hash rows + full PLE layer CPU reference
  implemented; missing ops now PLE GPU kernels (Q8_0 table gather, BF16
  key/value, gate/conv), QSA indexer/key pool, GDN, grouped/batched MoE, MTP.

**Tests** (engine qwen4exp 8, total engine **13**):
- `ple_rows_hash_matches_reference_formula`: hand case `ctx=[2,1,4]`,
  `m=[3,5,7]` → `[13,23,61,71]`; per-head modulo/offset case `[3,1003,1,14]`;
  large u64 multiplier wrapping.
- `ple_rows_for_tokens_cut_on_eos`: tokens `[5, 2, 7]`, eos 2 →
  `[[5,5,11,11],[31,31,17,17],[31,31,17,17]]` (own EOS keeps its context;
  predecessor EOS cuts).
- `ple_layer_reference_hand_case`: hc=2, hidden=2, emb=2, kern=2, ngram=2;
  hand-derived expected residual `1 + 2·gate + silu(1)` (gate from
  `dot=2/√2`) and history `[0,1]` per channel; second call with preloaded
  lag-2 history 3.0 gives `0.5·3 + 1·1 = 2.5` → `1 + 2·gate + silu(2.5)`;
  gamma=1 with eps=1e-6 yields 0.99999976 (checked at 1e-5 tolerance).

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine **13**
  (qwen4exp 8: 4 GPU + 4 CPU), gguf 7, model 1, serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0: 912/912 roles, 0 missing; plan wording
  updated (PLE CPU reference in; PLE GPU + QSA/GDN/grouped MoE/MTP out).
- Dense `--spec off` 8-gen ids unchanged.

**Honest status / next.** PLE is CPU-reference only (no GPU path yet, no
qwen4exp forward yet). Next: PLE GPU (row hash host-side is already done by
`ple_rows`; then Q8_0 table row fetch, BF16 key/value GEMV via `gemv_bf16`,
grouped norm/gate/conv kernels), QSA indexer/key pool, GDN, grouped MoE, MTP.
Also open: batched MoE verify/prefill for qwen35moe; snapshot/memory tuning.

'''
