# Round 75 asset — Muse-Glimmer-1.5 DFlash2 draft GGUF (local, downloaded + inspected)

Read-only asset round: downloaded and inspected the published Muse-Glimmer-1.5
DFlash2 drafter GGUF. **No crate/doc/handoff edits, no GPU, no inference runs.**
Wrote only `S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` and `tools/ref/r75_dflash*`
(this file, `r75_dflash_download.log`, `r75_dflash_gguf.py`, `r75_dflash_gguf.txt`,
`r75_dflash_gguf_raw.txt`, `r75_dflash_gguf_inferdna*.txt`,
`r75_dflash_llama_{dflash,dflash2,speculative}.cpp` reference copies).

## TL;DR

- **Asset is local and verified**: `S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`,
  **1,883,987,232 B (1.755 GiB)**, sha256
  `06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9`
  (= HF LFS oid = `X-Linked-ETag`; matches remote size exactly).
- Arch `dflash`, **GGUF v3, 81 tensors, 38 metadata keys**, 5 layers, hidden 6656,
  FFN 19968, 32/8 heads × 128, vocab 202048, **2,772,159,744 params** (2.772 B;
  excludes shared target tok_embd/head), payload **1,870,902,272 B** (1.742 GiB)
  + 13,084,960 B tokenizer/tensor-info/padding.
- **It is a true DFlash2**: `fc` [33280,6656] (5 taps × target hidden 6656),
  `enc.output_norm`, per-layer `attn/ffn_conv_{base,proj}` (kernel 2, group 16),
  `selector_{predecessor,successor,hidden}` (rank 256, top-k 16), block 16,
  mask 201818, target layers `[2,14,26,38,50]`. No `token_embd.weight` /
  `output.weight` → shares the Muse target's IQ3_S embedding and Q5_K head.
- **All pairing numbers match round72** (`round72_spec_probe.md` §1.2/1.4):
  block 16, mask 201818, selector rank 256 / top-k 16, conv 2/16, taps
  `[2,14,26,38,50]`, hidden 6656, vocab 202048, 5 layers, 2.772 B params.
  The HF `target_layer_ids=[1,13,25,37,49]` are the **outputs** of 0-based layers
  1,13,25,37,49; the GGUF `dflash.target_layers=[2,14,26,38,50]` are the
  **inputs to 0-based target layers 2,14,26,38,50** (see §5).
- **Mismatches / things round72 did not know** are listed in §7; the important
  ones: Q4_K_M lives at repo root (not `dflash/`), base conv tensors have no
  `.weight` suffix, **no `dflash.logit_scale` / `dflash.final_logit_softcapping`
  / `selector_softcap_after_correction` / `embedding_scale` keys** (selector
  unary = *raw* target-head logits), draft `context_length` is 1048576 (not
  131072), and the draft is SWA-2048 on all 5 layers → draft KV can be a
  ~2064-token ring (~40 MiB F16), not a 131k/1M cache.
- **Semantics of the conv/selector/pairing were confirmed against upstream
  llama.cpp master** (`r75_dflash_llama_dflash.cpp`, `r75_dflash_llama_dflash2.cpp`,
  `r75_dflash_llama_speculative.cpp`; fetched 2026-12-21 from
  `https://raw.githubusercontent.com/ggml-org/llama.cpp/master/...`). Those are
  the reference used below; tandem's files cited by round72 have the same
  key/tensor names.

## 1. Source, URL, download, verification

| item | value |
|---|---|
| Repo | `unsloth/Muse-Glimmer-1.5-30B-GGUF` (Apache-2.0 base; same as round72) |
| Exact URL used | `https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` |
| Local path | `S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` |
| Command | `curl.exe -L -C - --retry 8 --retry-delay 3 --retry-all-errors --connect-timeout 30 -sS -o <out> <url>` |
| Size | `1,883,987,232` B = 1.755 GiB (1796.7 MiB) |
| sha256 | `06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9` |
| HF LFS oid | `06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9` |
| X-Linked-ETag | `"06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9"` |
| xetHash / CDN etag | `80317d7a8ae10739a79103182d528c7dc4aba3d0a8e33369523d3880e6dd284a` |
| Log | `tools/ref/r75_dflash_download.log` |

HF API tree (fetched 2026-12-21, `api/models/<repo>/tree/main[/dflash]`):

- `unsloth/Muse-Glimmer-1.5-30B-GGUF` **root**: `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
  1,883,987,232 B (the file downloaded). No Q8_0 at root.
- `unsloth/.../dflash/`: `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` 2,959,526,912 B
  (lfs `39f9f578…`), `-BF16.gguf` 5,558,099,616 B (`0ef1a455…`),
  `-NVFP4.gguf` 1,883,991,360 B (`65e1f9aa…`). **No Q4_K_M inside `dflash/`.**
- `AtomicChat/Muse-Glimmer-1.5-30B-GGUF` alternates (not downloaded):
  `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` 1,573,620,736 B (`ade49be1…`, smallest),
  `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` 2,959,526,912 B (`b261158b…`).

So the round72 note "Q8_0 in `dflash/`, Q4_K_M 1.88 GB" is right; the exact
Q4_K_M URL is the repo-root `resolve/main/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`.

## 2. GGUF layout

`GGUF v3, 81 tensors, 38 metadata keys, alignment 32` (`inferdna2 gguf`:
data offset 13,084,960; tensor table ends at 13,084,929, padded to 32).
Data offset 13,084,960 + payload 1,870,902,272 = 1,883,987,232 = file size. ✔
Tensor order in the file: `selector_hidden.weight`, `selector_predecessor.weight`,
`selector_successor.weight`, `fc.weight`, `enc.output_norm.weight`,
`blk.0.*` (15) … `blk.4.*` (15), `output_norm.weight`.

## 3. Full metadata (all 38 keys; exact values from `r75_dflash_gguf_raw.txt`)

Evidenced by `tools/ref/r75_dflash_gguf.py` (own parser, all value types incl.
bool arrays) and cross-checked with `inferdna2 gguf` (`r75_dflash_gguf_inferdna_utf8.txt`).

| key | type | value |
|---|---|---|
| general.architecture | str | `dflash` |
| general.type | str | `model` |
| general.size_label | str | `2.8B` |
| general.name | str | `Muse-Glimmer-1.5-30B-assistant` |
| general.file_type | u32 | `14` (MOSTLY_Q4_K_M) |
| general.quantization_version | u32 | `2` |
| dflash.block_count | u32 | **5** |
| dflash.context_length | u32 | **1048576** |
| dflash.embedding_length | u32 | **6656** |
| dflash.feed_forward_length | u32 | **19968** |
| dflash.attention.head_count | u32 | **32** |
| dflash.attention.head_count_kv | u32 | **8** |
| dflash.attention.key_length | u32 | 128 |
| dflash.attention.value_length | u32 | 128 |
| dflash.attention.causal | bool | **false** (non-causal over the block) |
| dflash.attention.sliding_window | u32 | **2048** |
| dflash.attention.sliding_window_pattern | bool[5] | `[true, true, true, true, true]` (all 5 SWA) |
| dflash.attention.layer_norm_rms_epsilon | f32 | 1e-5 |
| dflash.rope.freq_base | f32 | 500000.0 |
| dflash.block_size | u32 | **16** |
| dflash.conv_kernel_size | u32 | **2** |
| dflash.conv_group_size | u32 | **16** |
| dflash.selector_rank | u32 | **256** |
| dflash.selector_top_k | u32 | **16** |
| dflash.target_layers | array[i32/u32] len 5 | **[2, 14, 26, 38, 50]** |
| tokenizer.ggml.model | str | `gpt2` |
| tokenizer.ggml.pre | str | **`inkling2`** (target has `llama4` — see §7) |
| tokenizer.ggml.tokens | str[202048] | same sha256 as target tokens array |
| tokenizer.ggml.token_type | i32[202048] | same as target |
| tokenizer.ggml.merges | str[439802] | same sha256 as target merges array |
| tokenizer.ggml.bos_token_id | u32 | 200000 |
| tokenizer.ggml.eos_token_id | u32 | 200001 |
| tokenizer.ggml.padding_token_id | u32 | 200018 |
| tokenizer.ggml.eot_token_id | u32 | 200008 |
| tokenizer.ggml.mask_token_id | u32 | **201818** (`<|reserved_special_token_1818|>`) |
| tokenizer.ggml.add_bos_token | bool | true |
| tokenizer.ggml.add_sep_token | bool | false |
| tokenizer.chat_template | str (17034 chars) | Muse chat template (same family as target; unused for drafting) |

**Keys that are ABSENT (important)**: `dflash.logit_scale`,
`dflash.final_logit_softcapping`, `dflash.selector_softcap_after_correction`,
`dflash.embedding_scale`, `dflash.has_markov_context`, `dflash.sample_from_anchor`,
`dflash.rope.dimension_sections`, `dflash.target_feature_tap`,
`dflash.hyper_connection.count`, `dflash.attention.scale`,
`dflash.attention.value_scale`, `dflash.context_length` override keys,
`dflash.attention.rope_pattern`, `general.base_model.*`.
Consequences in §6/§7.

## 4. Tensor inventory (81 tensors)

Full per-tensor dump: `tools/ref/r75_dflash_gguf.txt` / `r75_dflash_gguf_raw.txt`;
`inferdna2 gguf` dump: `r75_dflash_gguf_inferdna_utf8.txt`. Dims are GGUF
`[ne0, ne1, …]` (= PyTorch `[out, in]` reversed, i.e. `ne0` is the matmul input
width / row length). Total **2,772,159,744 params**, **1,870,902,272 B**.

| group | count | params | bytes | % of payload |
|---|---|---|---|---|
| `blk.0..4.*` (5 × 15 tensors) | 75 | 2,445,482,240 | 1,535,943,680 (1.430 GiB) | 82.1% |
| `fc.weight` | 1 | 221,511,680 | 124,600,320 (118.8 MiB) | 6.7% |
| `selector_{predecessor,successor,hidden}.weight` | 3 | 105,152,512 | 210,305,024 (200.6 MiB) | 11.2% |
| `enc.output_norm.weight` + `output_norm.weight` | 2 | 13,312 | 53,248 | ~0 |
| **total** | **81** | **2,772,159,744** | **1,870,902,272 (1.742 GiB)** | 100% |

Per block (identical across `blk.0..4`, 489,096,448 params / 307,188,736 B):

| tensor | dims | ggml type | params | bytes | role |
|---|---|---|---|---|---|
| `blk.N.attn_norm.weight` | [6656] | F32 | 6,656 | 26,624 | pre-attn RMSNorm |
| `blk.N.attn_q.weight` | [6656, 4096] | Q4_K | 27,262,976 | 15,335,424 | 32 heads × 128 |
| `blk.N.attn_k.weight` | [6656, 1024] | Q4_K | 6,815,744 | 3,833,856 | 8 KV heads × 128 |
| `blk.N.attn_v.weight` | [6656, 1024] | Q4_K | 6,815,744 | 3,833,856 | 8 KV heads × 128 |
| `blk.N.attn_output.weight` | [4096, 6656] | Q4_K | 27,262,976 | 15,335,424 | o-proj |
| `blk.N.attn_q_norm.weight` | [128] | F32 | 128 | 512 | per-head RMSNorm (Q) |
| `blk.N.attn_k_norm.weight` | [128] | F32 | 128 | 512 | per-head RMSNorm (K) |
| `blk.N.ffn_norm.weight` | [6656] | F32 | 6,656 | 26,624 | pre-FFN RMSNorm |
| `blk.N.ffn_gate.weight` | [6656, 19968] | Q4_K | 132,907,008 | 74,760,192 | SwiGLU gate |
| `blk.N.ffn_up.weight` | [6656, 19968] | Q4_K | 132,907,008 | 74,760,192 | SwiGLU up |
| `blk.N.ffn_down.weight` | [19968, 6656] | Q4_K | 132,907,008 | 74,760,192 | SwiGLU down |
| `blk.N.attn_conv_base` | [6656, 2, 2] | **F32** | 26,624 | 106,496 | DFlash2 conv base, side 0/1, kernel 2 |
| `blk.N.attn_conv_proj.weight` | [6656, 1664] | **BF16** | 11,075,584 | 22,151,168 | dynamic coeff proj: 6656→1664 = (416 groups × 2 taps × 2 sides) |
| `blk.N.ffn_conv_base` | [6656, 2, 2] | **F32** | 26,624 | 106,496 | same, FFN |
| `blk.N.ffn_conv_proj.weight` | [6656, 1664] | **BF16** | 11,075,584 | 22,151,168 | same, FFN |

Non-block tensors:

| tensor | dims | type | params | bytes | role |
|---|---|---|---|---|---|
| `fc.weight` | [33280, 6656] | Q4_K | 221,511,680 | 124,600,320 | encoder input projection: 5 taps × 6656 → 6656 |
| `enc.output_norm.weight` | [6656] | F32 | 6,656 | 26,624 | RMSNorm after `fc`, before KV injection / selector |
| `output_norm.weight` | [6656] | F32 | 6,656 | 26,624 | draft decoder final RMSNorm (before shared target LM head) |
| `selector_hidden.weight` | [6656, 256] | BF16 | 1,703,936 | 3,407,872 | H: draft hidden 6656 → rank 256 |
| `selector_predecessor.weight` | [256, 202048] | BF16 | 51,724,288 | 103,448,576 | A: 256-dim embedding per token (predecessor a) |
| `selector_successor.weight` | [256, 202048] | BF16 | 51,724,288 | 103,448,576 | B: 256-dim embedding per token (candidate b) |

**No** `token_embd.weight`, **no** `output.weight`, no `d2t`, no `markov_*`,
no `ctx_mix` / `ctx_norm` / `attn_k_ctx` / `attn_v_ctx` (plain DFlash2, not
DSpark/LiliCorr), no post-attn/FFN norms, no attention biases/sinks, no
`rope_freqs` tensors, no `token_embd_norm`.

### Quant-type summary (file is "Q4_K_M" but mixed)

| type | count | tensors | bytes |
|---|---|---|---|
| Q4_K | 36 | 7 per block (q/k/v/o, gate/up/down) + `fc.weight` | 1,437,696,000 |
| BF16 | 13 | 5×(`attn_conv_proj`,`ffn_conv_proj`) + `selector_hidden`, `selector_predecessor`, `selector_successor` | 431,816,704 |
| F32 | 32 | 5×(`attn_norm`,`ffn_norm`,`attn_q_norm`,`attn_k_norm`,`attn_conv_base`,`ffn_conv_base`) + `enc.output_norm` + `output_norm` | 1,389,568 |

Notes: selector tables and conv projections are **BF16, not Q4_K** (431.8 MB,
~23% of weights); `fc` is Q4_K. A runtime can either implement BF16 matmul/
get_rows or widen BF16→F32 at load (+431.8 MB RAM if the BF16 copies are then
dropped; or +431.8 MB if kept, ~2.2 GiB total).

## 5. Pairing with the local Muse target

Target: `S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf`, 11,186,016,352 B,
arch `muse-glimmer`, 52 layers, hidden 6656, FFN 19968, 32/2 KV heads × 128,
vocab 202048, SWA 2048 with pattern `[1,1,1,0]`×13, rope base 500000,
`logit_scale=0.1961161345`, `final_logit_softcapping=20`, rms eps 1e-5.
Tensors include `token_embd.weight` [6656,202048] IQ3_S and `output.weight`
[6656,202048] Q5_K, `output_norm.weight` [6656] F32, q/k norms [128].

**Taps.** `dflash.target_layers = [2,14,26,38,50]`:
- Conversion comment (`conversion/muse_glimmer.py:185-187` upstream):
  *"dflash.target_layers[k] refers to the inputs going into the ith layer, which
  come from the (i-1)th layer's output. The transformers configuration refers
  to the outputs being recorded."* → `add_target_layers([x+1 for x in target_layer_ids])`.
- Therefore HF `target_layer_ids=[1,13,25,37,49]` = **outputs of 0-based layers
  1,13,25,37,49**; GGUF `[2,14,26,38,50]` = **inputs to 0-based layers
  2,14,26,38,50**, i.e. the residual `inpL` at the **start of the 0-based target
  loop iterations `il = 2,14,26,38,50`** (before that layer's `attn_norm`),
  equivalent to the output of 0-based layers `1,13,25,37,49`.
  Upstream reference: `muse-glimmer.cpp:80-81` `res->t_layer_inp[il] = inpL;`
  (0-based `il`), `common/speculative.cpp:1300-1304`
  `llama_get_embeddings_layer_inp(ctx_tgt, target_layer_ids[k])`.
  **Off-by-one warning:** in a 0-based MuseCpu layer loop capture `x` at the
  top of layers **2,14,26,38,50**; do not capture at 1,13,25,37,49 and do not
  capture the post-layer output `x` after layer 2. (Round72's "start of layers
  [2,14,26,38,50]" is correct.) All 5 taps are SWA layers (`il % 4 == 2`).
  Tap order = ascending list order `[2,14,26,38,50]`, concatenated along the
  channel axis: `[5 × 6656] = 33280` per target position = `fc` input width.
  Upstream context-length check: `n_embd_inp_enc = len(taps) × target.n_embd`
  (`llama_ctx.cpp:281-285`); `fc` [33280, 6656] matches exactly. Taps are
  **layer inputs**, not attention inputs (`dflash.target_feature_tap` absent →
  default `layer_input`; upstream `speculative.cpp:1140-1146`).

**Encoder / draft KV injection (reference `dflash.cpp:260-280, 299-317, 412-455`).**
For each target position `t` whose taps were captured (all positions of a
prefill/verify batch): `feat = concat_5taps[t]` (33280) → `fc` (Q4_K) → RMSNorm
`enc.output_norm` → `inp_g` (6656). Then per draft layer `il`: `Kcur = wk[il] @
inp_g`, `Vcur = wv[il] @ inp_g`, reshape (8,128), RMSNorm `attn_k_norm`,
RoPE at target position `t`, store into draft KV at position `t`. (No `fc_norm`,
no `ctx_mix` in this GGUF.) So the draft KV for context comes from the fused
encoder output, not from raw target hidden states, and draft attention has its
own 8-KV-head layout (the target's 2-KV-head cache is not reused).

**Draft block (reference `speculative.cpp:1341-1358, 1687-1847`; `dflash.cpp:514-654`).**
Token batch = `[id_last, MASK × n_draft]` at positions `pos0..pos0+n_draft`,
`n_draft ≤ block_size-1 = 15` (so block 16 = anchor + 15 mask slots, 15 draft
tokens max; `MASK=201818`). Anchor `id_last` = last verified/committed token id.
- Input embedding: `ggml_get_rows(target token_embd, tokens)` = **raw target
  IQ3_S rows**, no embedding norm, no scale (`token_embd_norm` absent,
  `dflash.embedding_scale` absent; `dflash.cpp:517-526`). Note this is *not*
  Muse layer-0's RMSNorm'd embedding; it is raw rows (round72 open question (b)
  — reference resolved to raw; validate acceptance).
- 5 layers, each: `noise_norm = rmsnorm(x, attn_norm)` → conv side 0 →
  Q/K/V (Q 32×128, K/V 8×128; q/k norm per 128) → **NeoX RoPE** at position
  `pos0+i` (see §7; `dflash.rope.freq_base=500000`, no sections) →
  **non-causal attention over injected context KV + all block positions**
  (SWA 2048 on all layers) → o-proj → conv side 1 → `x = x + attn` →
  `ffn_inp = x` → `rmsnorm(x, ffn_norm)` → conv side 0 → SwiGLU gate/up/down →
  conv side 1 → `x = x + ffn`. No post-norms, no biases, no attn gate.
  QK scale = 1/sqrt(128).
- Final `output_norm` → draft hidden `h` (6656). `res->t_embd = h`.
- Logits: `logits = target output.weight (Q5_K) @ h` (the draft has no own
  head; target `output_norm` is NOT applied, draft `output_norm` is). No d2t.
  There are **no draft logit transforms** in this GGUF, so reference applies
  **none** (`dflash.cpp:665-676`: `f_logit_scale=0`, `f_final_logit_softcapping=0`)
  → `U_t` = **raw** target-head logits, *not* Muse's `0.196116` scale or
  `tanh` softcap 20. (See §7 risk 1.)

**DFlash2 dynamic conv (reference `dflash2.cpp:28-116`).** Per block, per token
t (within-block local, zero-padded before block start; blocks independent):
- `attn_conv_proj.weight` [6656, 1664]: `dynamic = proj @ hidden` → reshape
  `(n_groups=416, kernel=2, side=2)` per token; `n_groups = 6656/16`.
- `attn_conv_base` [6656, 2, 2] = per-channel base for (tap, side).
- `weight[ch, tap, side] = base[ch, tap, side] + dynamic[group(ch), tap, side]`
  (dynamic coeff broadcast over the 16 channels of the group).
- `out[t, ch] = Σ_{tap=0..1} weight[ch, tap, side] * x[t-tap, ch]` (tap 1 reads
  the previous block position; block start pads 0).
- Applied 4× per layer: **attn in** (side 0, on attn-normed input, before
  Q/K/V), **attn out** (side 1, on attention output before residual add),
  **FFN in** (side 0, on ffn-normed input before SwiGLU), **FFN out** (side 1,
  on FFN output before residual add). `dflash2.cpp:535-539, 598-601,
  615-619, 629-632`. Cost: 4 × 2 × 16 × 6656 × 2 ≈ 1.7 MFLOP/token/layer-ish
  — tiny; the only matmul is proj [6656→1664] BF16 (11.08 M MACs/token/layer).

**Selector (reference `dflash2.cpp:118-213`; `speculative.cpp:1760-1845`; blog
`https://inco.ai/blog/dflash2/`).** Per block position `i=1..n_draft`:
- `U_t(b)` = top_k=16 candidates from target-head logits at that row
  (`ggml_top_k`; candidate ids + their logits).
- `H(h_t) = selector_hidden [6656,256] @ h_t` → gate `g` (256).
- `A(a) = selector_predecessor` row for predecessor token `a` (256);
  `B(b) = selector_successor` row for candidate `b` (256).
- `S_t(a,b) = U_t(b) + <A(a) ⊙ g, B(b)>` (rank-256 dot; no post-softcap in
  this GGUF: `dflash.selector_softcap_after_correction` absent and
  `f_final_logit_softcapping=0`).
- Lattice row packed as f32[6656]: `[16 candidate ids | 16×16 scores
  (predecessor-major: +16 + pred_idx*16 + cand_idx) | zero pad]`, one row per
  block position; row 0 (anchor) all zeros. GGML `h_nextn` output; no logits
  consumed by the selector walk.
- Walk (greedy): start `pred_idx=0`; for `i=1..n_draft`: scores =
  `row[16 + pred_idx*16 .. +16]`; `pred_idx = argmax(scores)`; emit
  `candidate_id = row[pred_idx]`. (Position 1's predecessor is the anchor
  token id; graph repeats the anchor row across pred indices.) Sampling form
  optional/not needed for greedy.
- The 16 candidates/scores fit in 272 of 6656 f32 slots; padding is ignored.
  `n_embd ≥ top_k*(top_k+1)` is checked (`dflash2.cpp:13`; 6656 ≫ 272).

**Verification / rollback.** Target verify is the existing `verify_drafts`
(N drafts followed by target logits) and greedy accept/rollback as in round73/74;
the draft block yields up to 15 drafts per target pass instead of k≤8
prompt-lookup drafts. After a target forward, the target taps of the
newly-committed positions must be run through the encoder and injected into
the draft KV ring at their positions; rejected positions' draft KV entries are
never read / are overwritten (ring cache with SWA 2048). Draft KV is
conceptually keyed by target position; anchor/context positions < `pos0` are
already injected, block positions `pos0..pos0+n_draft` are written by the draft
decode itself (the graph writes their K/V into the cache). The exact
accepted-prefix injection policy is a runtime design choice; reference
`inject()` (`speculative.cpp:1190-1329`) injects the target batch rows into
the draft cache at their target positions and `draft()` then reads them.

## 6. What the runtime must load / compute

**Loader**: recognize arch `dflash` (currently no `dflash` arm in crates; only
`muse-glimmer`), read dflash.* keys and all 81 tensors. Required types:
Q4_K (36 tensors; `q4k_dot`/GEMM already exist? check engine), BF16 (13; conv
proj 6656×1664 and selector rows/matmul), F32 (norms/conv base). No tokenizer
needed from the draft (use the target's; tables are identical anyway).

**Shared target tensors**: `target.token_embd` [6656,202048] IQ3_S (raw rows for
anchor/MASK input and for `id_last`), `target.output` [6656,202048] Q5_K (raw
head logits for 16 block rows). Target `output_norm` must NOT be applied to
draft hidden; draft `output_norm` is applied. Target head batching: 16 rows ×
202048 × 6656 → 21.5 B MACs = **43 GFLOP** per draft round; reuse/extend the
round74 `q5k_dot_q8k_many`/`gemm_q5k_batch` path (needs raw, pre-scale/softcap
logits; currently `forward_chunk_opts` applies logit_scale+tanh softcap after
the head — for selector U_t take the raw matmul output).

**Target changes**: capture the 5 layer inputs (at start of 0-based layers
2,14,26,38,50) for every token of every target forward (prefill chunk + verify
batch), as f32 `[m][5][6656]` = 133,120 B/token (130 KiB/token): 2.03 MiB for a
16-token block, 6.98 MiB for the 55-token p2 prompt; if only a block's new
positions are injected each pass, no full-prefix tap buffer is needed (only
the draft KV ring, below). If a design retained all taps for a 131k context it
would be 16.25 GiB — don't; stream/inject. `MuseCpu` currently only keeps last
`x`; add per-layer tap capture (a copy per tap, negligible vs 52-layer compute).

**Draft FLOPs** (per 16-token block, from tensor shapes): blocks 78.2 GFLOP
(5 × 489.1 M MACs/token × 16 × 2), `fc` 7.1 GFLOP (only for new target
positions, not all 16 block rows — block rows don't go through `fc`; they use
raw token embeddings), `selector_hidden` 0.05 GFLOP; `fc` over 16 new target
positions = 7.1 GFLOP; target head over 16 rows = 43 GFLOP; target verify pass
(52 layers, 16 tokens) is the dominant cost (existing verify: ~190 ms/pos at
k=8 incl. head, round74). Draft ~85 GFLOP + head 43 GFLOP per 16-token round:
on the order of **0.3–0.9 s** draft + head for Q4_K/BF16 on this CPU
(estimate; round72's 0.3–0.8 s for Q8_0 is consistent, Q4_K is half the bytes).
Compare: baseline 16 decode tokens ≈ 9.2–10.0 s (loaded window), prompt-lookup
k8 ≈ 3.7–3.8 s, verify(k8) ≈ 1.54 s. Potential is real but **acceptance of
DFlash2 on the IQ3_XXS target is unmeasured** (no inference runs allowed this
round).

**Draft KV memory**: F16 = 5 layers × 8 kv heads × (128+128) × 2 B = **20,480
B/token (20 KiB/token)**; F32 = 40,960 B/token.
- Full-context cache: 131,072 → 2.5 GiB F16 (5.0 GiB F32); 1,048,576 → 20 GiB
  F16 (40 GiB F32) — not acceptable on this box.
- **SWA ring**: all 5 layers are SWA 2048; reference uses the sliding cache
  (`use_iswa`, `dflash.cpp:354-359, 380-409`). The draft only ever attends to
  the last `2048 + block` positions, so a ring of `<= 2048+16` positions is
  enough: **~40.3 MiB F16** (+ block scratch). Keep the ring keyed by target
  position modulo 2064, inject only the last ~2048 target positions, and
  overwrite on rollback/advance. (If a simpler full cache is preferred for
  first bring-up: 2.5 GiB @131k F16.)

**Weights memory**: 1.742 GiB mmap/read (file 1.755 GiB); + 2.03 MiB tap
scratch; + ~40 MiB KV ring (F16); + activations (~16 × 6656 × 4 × a few
buffers ≈ a few MiB); + optionally +0.43 GiB if BF16 is widened to F32. Total
additional resident beyond target ≈ **~1.8–2.3 GiB** (mmap-friendly).

## 7. Mismatches / risks vs `round72_spec_probe.md`

1. **Selector logit transforms / `U_t` (highest accuracy risk).** Round72 open
   question (a): assistant `config.json` has no `output_multiplier` /
   `final_logit_softcapping`, and the GGUF indeed has **no `dflash.logit_scale`,
   **no `dflash.final_logit_softcapping`**, **no
   `dflash.selector_softcap_after_correction`**. Reference then applies **no
   scale and no softcap** to the target-head logits fed into the selector
   (`dflash.cpp:665-676`), and no post-correction softcap. This conflicts with
   the Muse target's own logits being scaled by 0.196116 and tanh-softcapped at
   20 for sampling. A Muse DFlash2 runtime should follow the reference (raw
   U_t) first; if acceptance is poor, test `U_t` with the target's transforms.
   Greedy verification itself is unaffected (positive scale + monotone softcap
   preserve argmax). Note Muse acceptance/verify logits are still the target's
   transformed logits — only the draft selector unary is raw.
2. **Embedding convention.** Draft has no `token_embd`, no `token_embd_norm`,
   no `embedding_scale`; reference uses **raw target `token_embd` rows** for
   `id_last`/MASK (`dflash.cpp:517-526`), not Muse's layer-0 RMSNorm'd
   embeddings (round72 open question (b)). Validate acceptance; if poor, try
   RMSNorm'd rows (cheap one-line experiment).
3. **Tensor names**: `selector_predecessor` / `selector_successor` /
   `selector_hidden` actually carry a `.weight` suffix
   (`selector_hidden.weight`, etc.). The conv **base** tensors are
   `blk.N.attn_conv_base` / `blk.N.ffn_conv_base` with **no `.weight` suffix**
   (F32 [6656,2,2]); the proj tensors are `blk.N.attn_conv_proj.weight` /
   `blk.N.ffn_conv_proj.weight` (BF16 [6656,1664]). Round72's regex
   (`r72_spec_gguf_keys.py`, required `.weight`) would miss the bases; don't
   copy that pattern. `output.weight` is absent (the marker list in
   `r75_dflash_gguf.txt` is exact-match for `output.weight`/`token_embd`, so it
   shows absent; exact names are in `r75_dflash_gguf_raw.txt`).
4. **Q4_K_M location**: root, not `dflash/`; `dflash/` holds Q8_0/BF16/NVFP4.
   Q4_K_M is 1.88 GB and contains BF16 selector/conv (431.8 MB); Q8_0 2.96 GB
   would be ~1.1 GB bigger with same selector BF16? (Q8_0 file layout not
   inspected; Q4_K_M verified).
5. **`tokenizer.ggml.pre` differs**: target `llama4`, draft `inkling2`. The
   token/merges/token_type arrays are byte-identical (verified sha256 over the
   raw tokenizer arrays) and all ids (bos 200000, eos 200001, eot 200008,
   pad 200018, mask 201818) match; `tokenizer.ggml.pre` only affects the
   tokenizer's pretokenizer used when *tokenizing* — the draft doesn't tokenize
   and the runtime uses the target's tokenizer. Non-blocking; do not feed the
   draft tokenizer to text.
6. **Draft `context_length` is 1,048,576**, same as target (round72 guessed
   131072 from other drafts). No clamp discrepancy for this file; metadata alone
   doesn't say how much context the draft was trained on, and SWA-2048 bounds
   attention anyway.
7. **RoPE**: draft GGUF has only `dflash.rope.freq_base=500000`; no
   `rope.dimension_sections`, no explicit rope type. Upstream `LLM_ARCH_DFLASH`
   uses **NeoX (rotate_half) RoPE** (`tools/ref/llama_model.cpp:4047-4053`), and
   `conversion/muse_glimmer.py:194` says "DFlash defaults to NEOX (rotate_half)
   rope". The target uses NORM RoPE on its SWA layers; the draft is a separate
   model and must use **NeoX**, not the target's NORM/NoPE convention.
   (Config `rope_type: default` in HF → rotate_half = NeoX in llama.cpp.)
8. **Non-causal attention**: `dflash.attention.causal=false` is a bool (not an
   array); `sliding_window_pattern` is a **bool array** `[true×5]` (target's
   pattern is ints). Draft attention is non-causal over the block (block tokens
   attend to each other + context), SWA 2048 on all 5 layers.
9. **Target taps**: all 5 taps are SWA layers (0-based 2,14,26,38,50); capture
   is the residual before `attn_norm` of those layers. The captures must happen
   on **every** target forward (prefill chunks and verify batches); `MuseCpu`
   chunked prefill currently does layer-major loops — taps for a chunk are only
   complete after the layer-2/14/26/38/50 computations of that chunk, so either
   capture during the loop (5 small copies per token) or add a second pass.
   Careful: prefill chunk 16 processes layers in order for all 16 positions;
   the tap at layer 2 is the residual after layers 0-1 for the chunk, etc.
10. **Target verify size**: draft yields up to 15 drafts; existing Session
    `--spec-k` cap is 8 (`SPEC_MAX_DRAFTS=8` in engine) — DFlash2 needs a block
    of up to 15 verified positions (plus anchor), i.e. a 16-token verify pass.
    `verify_drafts` currently rejects >8; either raise the cap (target verify
    handles m=16 as a prefill-like chunk) or clamp n_draft ≤ 8 first
    (still block 16? block size = min(tokens_per_block, 16), so k≤8 → block 9
    tokens; the graph handles `block_size<16`, but the drafted block length
    should ideally be 15 to match training). Also greedy-only first.
11. **Draft `output_norm` vs target `output_norm`**: both exist ([6656] F32);
    reference uses the **draft's** `output_norm` before the shared target head,
    and the target's `enc.output_norm` is only for the encoder. Don't mix them.
12. **No `dflash.embedding_scale`**: Muse target's `logit_scale=0.196116` is
    *not* an embedding scale; reference `f_embedding_scale=0` → no scaling of
    raw target token rows.
13. **Unsupported-in-crates**: `inferdna2 gguf` already dumps arch `dflash`
    fine (81 tensors, 38 keys); the model loader/engine has no `dflash` arm.
    `--spec draft` still goes to the dense-draft path; Muse `--spec` only
    allows `prompt`/`auto`; nothing here changes that.
14. **Acceptance unknown**: no run of the 30B target with this draft was made
    (forbidden this round). DFlash2/Q4_K_M draft on a 30B IQ3_XXS target needs
    an ids-equal-baseline + acceptance/speed benchmark before enabling.
15. **Reference version caveat**: upstream master (fetched 2026-12-21) has
    DFlash2 (`VARIANT_DFLASH2`, `dflash2.cpp`, `dflash.selector_softcap_after_correction`,
    `target_feature_tap`, etc.). Round72 cited a "tandem" fork with the same
    file names; key/tensor names match, but if the implementation round follows
    tandem's exact `common/speculative.cpp:1289-1368,1633-1793`, re-check the
    lattice-row layout and injection policy against that revision. Copies of
    the upstream reference are saved: `r75_dflash_llama_dflash.cpp`,
    `r75_dflash_llama_dflash2.cpp`, `r75_dflash_llama_speculative.cpp`.

## 8. Files written (all under allowed scope)

- `S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` — the asset (1,883,987,232 B).
- `tools/ref/r75_dflash_download.log` — URL, HEAD headers, tree metadata, hash
  verification, AtomicChat alternates.
- `tools/ref/r75_dflash_gguf.py` — GGUF metadata/tensor dump + memory model
  (`raw` all 38 keys, full tensor table, marker checks, KV/tap/FLOP estimates).
- `tools/ref/r75_dflash_gguf.txt` — grouped tensor inventory + metadata summary.
- `tools/ref/r75_dflash_gguf_raw.txt` — every key and tensor line.
- `tools/ref/r75_dflash_gguf_inferdna.txt` — raw `inferdna2 gguf` dump (UTF-16LE),
  `r75_dflash_gguf_inferdna_utf8.txt` — same converted to UTF-8,
  `r75_dflash_gguf_inferdna.err` — empty (exit 0).
- `tools/ref/r75_dflash_asset.md` — this file.
- `tools/ref/r75_dflash_llama_dflash.cpp`, `r75_dflash_llama_dflash2.cpp`,
  `r75_dflash_llama_speculative.cpp` — upstream llama.cpp master reference
  copies (fetched 2026-12-21; read-only reference, not built here).

No edits to crates, `docs/`, `tools/ref/round*_handoff.md`, or existing r72
artifacts. No GPU, no 30B inference runs.

## 9. Suggested next steps (implementation round, not started)

1. Loader: `dflash` arch + tensor table (Q4_K/BF16/F32; conv base no suffix),
   validate `target_layers` against target n_layer/hidden, `fc` width 33280.
2. `MuseCpu`: capture 5 tap rows per token (start of 0-based layers
   2,14,26,38,50), expose them for a batch; keep existing `verify_drafts`
   (extend max drafts to 15/16 or clamp).
3. `muse_dflash2.rs`: encoder (fc Q4_K + RMSNorm), conv (F32 base + BF16 proj),
   5-layer non-causal SWA attention with NeoX RoPE, q/k norms, SwiGLU, draft
   output_norm, shared target head for raw logits, selector top-k + lattice
   packing/walk; draft KV ring (SWA 2048) built from injected context K/V.
4. Session: `--spec draft` for Muse when draft arch `dflash`/taps match; block
   loop (anchor `id_last` + 15 MASK, draft walk, target verify 16, accept/rollback,
   inject accepted positions); greedy first; capability/flow/docs update.
5. Benchmark vs baseline on p2 + non-repetitive prompt: ids exact at 0 drafts
   accepted (and greedy sound), acceptance rate, draft cost, end-to-end speed;
   A/B the raw-vs-transformed `U_t` and raw-vs-normed embedding questions if
   acceptance is weak. Fallback if DFlash2 is too slow: prompt-lookup stays
   default (round73/74).
