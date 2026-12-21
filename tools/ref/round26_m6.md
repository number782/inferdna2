### 2.30 Round 26: IQ CPU-kernel diagnosis + qwen35/qwen4 tokenizer + architecture scoping

**IQ CPU kernels: validated per type, IQ4_XS formula corrected, ERNIE stays disabled.**
- Added the diagnostic override `INF_CPU_SHARE_TYPES` (comma list of `q4_k`,
  `q6_k`, `iq3_xxs`, `iq3_s`, `iq4_xs`) to `cpu_share::supported()`. Default
  remains Q4_K/Q6_K only.
- Isolated the ERNIE CPU-share divergence (Round 25) by forcing CPU use per
  expert type on ERNIE p2 ctx4096 f16 8-gen (baseline
  `[23,23,2107,524,2348,274,1530,1597]`):
  * loop-only (all IQ types allowed, `INF_CPU_SHARE_MIN=9`, no CPU assignment):
    ids identical -> ERNIE hybrid loop ordering/dense layer/shared expert/pre-attn
    sequencing is correct.
  * `iq3_xxs` only: ids identical -> IQ3_XXS gate/up/down kernel correct.
  * `iq3_s,iq3_xxs`: ids identical -> IQ3_S gate/up kernel correct.
  * `iq3_s,iq4_xs`: diverged -> **IQ4_XS down kernel/port mismatch**.
- Root cause: the GPU decode down kernel `moe_down_accum_iq.comp` reads
  `scales_l` as one word at byte 4 and shifts by `4*(sub&1)`, while the
  `gemv_iq.comp` IQ4_XS branch and ggml's `dequantize_row_iq4_xs` use
  per-byte `scales_l[ib/2] >> 4*(ib%2)`. Porting the `gemv_iq` per-byte form
  gave wrong ERNIE ids vs the existing GPU path; using the down-kernel form
  (`whole word >> 4*(sub&1)`) reproduces baseline ids exactly. CPU IQ4_XS now
  mirrors the GPU decode formula with a comment. **Open question / potential
  GPU bug:** `moe_down_accum_iq` IQ4_XS vs the ggml reference (and
  `gemm_iq4xs_n64`) disagree on `scales_l` indexing; ERNIE decode baseline was
  not re-checked against llama with identical tokenization in this round
  (a raw llama-completion run differed because of BOS/prompt handling). Fix or
  confirm the GPU formula with a controlled token-identical llama comparison
  before enabling IQ CPU-share or changing ERNIE decode.
- ERNIE CPU-share remains **disabled**: scalar IQ kernels cost ~12 ms/expert
  wall (4 threads, row-split) vs 0.76 ms upload for 5.21 MiB, giving 4.7 t/s vs
  17.3 t/s baseline on 16-gen p2. AVX2 IQ3_XXS/IQ3_S/IQ4_XS kernels would be
  needed; even then ERNIE's ~2 ms/layer GPU window leaves little margin, so
  this is lower priority than the hybrid architecture work.

**qwen35 / qwen4 tokenizer support (architecture prep).**
- `inf-tokenizer`: added `QWEN35_PRETOKENIZER` (llama.cpp
  `LLAMA_VOCAB_PRE_TYPE_QWEN35`: explicit-case contractions, Unicode marks in
  words, digit-by-digit numbers) and accept `tokenizer.ggml.pre = qwen35` and
  `qwen4` (both use the qwen35 pre-tokenizer; qwen4's `ignore_merges` flag does
  not change the tested raw ids). `qwen2`/`qwen3` unchanged.
- Verified `inf tok` ids equal `llama-tokenize --ids --no-bos` on Qwen3.5-4B
  (`Qwen3.5-4B-UD-Q5_K_XL.gguf`), qwen35moe
  (`Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf`) and Qwen4 shard 1 for:
  `"The capital of France is 123."`, contractions
  (`I'm don't can't we're they'll I'd`), multi-space/newline text,
  `"1, 2, 3, 4, 5, 6,"`, `café — naïve 東京`, and a Python snippet — all
  byte-for-byte id matches (10/12/7/17/7/13 tokens).
- `inf gguf` byte-size table now covers IQ2_XXS (66 B/256), IQ2_XS (74),
  IQ1_S (50) and IQ1_M (56), so `inf gguf --verbose` can inspect the Qwen4
  split shards and all local hybrid models.

**Architecture scoping (measured from the local GGUFs; no engine work yet).**
- `qwen35` dense (`Qwen3.5-4B-UD-Q5_K_XL.gguf`, 3.15 GiB): 33 blocks
  (`blk.0..31` + MTP `blk.32`), hidden 2560, FFN 9216, 16 q / 4 kv heads,
  head_dim 256, partial RoPE (64 dims, 4 sections, theta 1e7), full attention
  every 4th layer (3,7,...,31), other layers Gated DeltaNet (`ssm_*`:
  conv_kernel 4, inner 4096, 16 k heads / 32 v heads ×128, state 128,
  dt_rank 32; `attn_qkv` 8192, `attn_gate` 4096, `ssm_out` 4096→2560),
  FFN Q5_K/Q6_K, MTP block (`nextn.eh_proj/enorm/hnorm/shared_head_norm`).
  Best stepping stone: same hybrid blocks as qwen35moe with dense FFN.
- `qwen35moe` (`Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf`, 12.97 GiB):
  41 blocks (40 + MTP `blk.40`), hidden 2048, 16/2 heads ×256, full attention
  at layers 3,7,...,39, Gated DeltaNet at the rest; 256 experts top-8, FFN 512
  (gate/up IQ2_S, down IQ3_XXS; MTP layer uses Q3_K), shared expert Q6_K
  (`ffn_gate_inp_shexp`, `ffn_*_shexp`), `attn_gate`/`attn_qkv` on linear
  layers, MTP `nextn.*` + `blk.40` full attention + MoE. Needs IQ2_S MoE
  kernels, Gated DeltaNet/conv/state kernels, MTP head, Q8_0/Q3_K decode.
- `qwen4exp` (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001/00002-of-00002.gguf`,
  14.8 + 20.8 GiB): 2 split shards (shard 1: 912 metadata+tensors; shard 2:
  one Q8_0 `per_layer_token_embd.weight` `[128,160003584]` = 21.76 GiB);
  arch `qwen4exp`: hidden 2048, 16/2 heads, 256 experts top-8 FFN 512,
  Gated DeltaNet + full attention every 4; **hyper_connections** (count 4,
  low_rank 256), **attention indexer** (4 heads ×128, top_k 2048),
  **PLE** (per-layer embeddings, ngram 3, 16 heads, per-layer input 128),
  IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_S/IQ3_XXS/IQ4_XS/Q4_K/Q5_K/Q6_K;
  `tokenizer.ggml.pre=qwen4` (tokenizer now matches). Much larger scope than
  qwen35moe: needs split-shard loader, IQ1_M/IQ2_XXS/IQ2_XS kernels,
  hyper-connections, indexer, PLE.
- Plan: implement the shared qwen35 hybrid block (Gated DeltaNet + full
  attention + MTP scaffolding) on the 3.15 GiB `Qwen3.5-4B` dense model first,
  then enable 256-expert qwen35moe (IQ2_S MoE); qwen4exp/split-GGUF later.

**Next:** qwen35 dense hybrid engine bring-up (config/validation, Gated
DeltaNet conv/recurrence/state + full attention with head_dim 256/partial
RoPE, MTP head) -> qwen35moe MoE; optionally AVX2 IQ kernels/ERNIE CPU-share
and the IQ4_XS GPU formula check; qwen4exp/split-GGUF after that.

