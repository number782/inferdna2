# femto-mini-1.0_26B — exact reference semantics + oracle

Status: 2026-12-24 ~00:45 local (Australia/Sydney). Owner: `femto-oracle`.
Audience: `femto-builder` / lead. Extracted from **llama.cpp master
`70138320ccbce7c21f6a59cb34c2d01f786dbbbe`** (2026-12-23T12:48Z) under
`tools/ref/femto_upstream/`, plus a 4-spot local patch (below) that was
**built and run on `S:\qwen4\femto-mini-1.0_26B.gguf`**. Line references are
to `tools/ref/femto_upstream/<path>`; `patched:` = `tools/ref/femto_oracle_work/llama_src/`.

---

## 0. Oracle status / what the builder can rely on

1. **Upstream master `70138320` does NOT support this model.** No upstream build
   (master, b8d32, `S:\qwen4\llama`, `tools/llama.cpp/b13413`) can load it.
   Missing, all confirmed by grep over the full tree:
   - `prism.hadamard.weight_block_sizes` unknown to upstream (0 hits repo-wide;
     0 GitHub issues/PRs mention it — PR #33292 is a different per-weight
     pre-scale). Only global `prism.hadamard.block_size` is read
     (`src/llama-model.cpp:2251-2265`).
   - `attn_rel` not in `is_foldable_weight` (`:2331-2361`).
   - `inkling2`/`inkling2_loop` not in prism arch whitelist (`:2313-2327`).
   - `sign_widths=[1152,2304,3072]` rejected by `width % global_block_size == 0`
     (`1152 % 256 != 0`, `:2290`).
   - b8d32's `inkling2.cpp` is semantically identical to master's (diff = graph
     refactors only: `get_memory_layers`, `fused_out_prod`, `mix_query`,
     view-based `control`; loop diff = 1 call).
2. **Oracle WORKS.** Patched master (`oracle_patch.diff`, 4 edits) built
   CPU-only (MSVC 14.51 / Ninja, no CUDA/Vulkan): coherent greedy output —
   `"The capital of France is"` → `" Paris.\n\nThe capital of France is"`
   (~563 ms/token decode, 16 threads). Coherent output after per-weight block
   sizes + `attn_rel` fold is strong evidence the fold interpretation is right.
3. **Reference outputs captured** under `tools/ref/femto_upstream/` — see §7:
   prompt1/Hello/chat/longctx logits + greedy ids, 378-tensor layer probe,
   tokenizer ids, golden PTQ1_0/prism vectors, patch diff. `ORACLE_STATUS.md`
   is the index.
4. **PTQ1_0 has no GPU/Vulkan/CUDA kernel in upstream llama.cpp** (CPU + SYCL
   only). A maintained `PrismML-Eng/llama.cpp` fork exists for `PTQ1_0`/`PQ2_0`/
   `dspark` Bonsai models and **does** have Vulkan PTQ1_0 GEMV shaders (f32/f16
   dequant + q8_1 integer dot; also CPU/CUDA/Metal/SYCL/HIP-generic), but **no
   Inkling arch, no prism per-weight blocks, no 32-wide FWHT** — it cannot load
   femto (round-117 scan `scan_femto_prior.md`). The
   oracle's CPU `ggml_vec_dot_ptq1_0_q8_0` uses **q8_0-quantized activations**
   (weights exact) → oracle logits differ from a pure f32 reference by a small
   amount (expect ~0.01–0.2); compare logit vectors/top-k, not tight-margin ids.
5. **EOS/EOT = 200006** (`<|content_model_end_sampling|>`) is NOT in upstream's
   text-based EOG list (`llama-vocab.cpp:3610-3645`) → load warning
   `special_eos_id is not in special_eog_ids` and llama does not stop on it.
   Builder must stop on 200006 itself. `llama-completion` needs `-no-cnv`
   (otherwise it enters conversation mode and crashes).

**Corrections / refinements vs `tools/ref/investigate_femto_mini.md`:**
- Report says b8d32's prism whitelist ignores `weight_block_sizes` — true, but
  **master also lacks it**; the model is ahead of upstream, not just b8d32.
- Fold rule `W_f = W·D·H`, forward `x' = H(D x)` is right; stored ggml weight
  column (input-major) is `w_f = H_block(D ⊙ w)` (signs first, then H).
- `attn_rel` **is** folded (block 256, signs 2304); its matmul reads the
  transformed `in0`.
- Sink: logit = `(Q·K)/√128 + relbias(dist) − sink[h,t]`, softmax over allowed
  keys plus an extra logit `0`, i.e. `p_j = exp(s_j)/(exp(sink)+Σ exp(s_j))`;
  sink is per (head, query-token), not scaled.
- Shortconv: `weight[0]` = **oldest** tap (`x_{t-3}`), `weight[3]` = current;
  dynamic `dyn[lag,h]` multiplies `x_{t-lag}`; residual is the **un-convolved
  current input**; divisor `√9=3` dynamic / `√5` otherwise. **The report's
  "normalized per feature group" is misleading: dynamic taps are NOT
  normalized**; "feature group" is just the 128-channel head group.
- Depth mix order: `[norm(blocks[-1]), …, norm(blocks[0]), norm(cur)]`; block-
  start layers **do not** add `attn_out` to `inpSA` (push `inpSA`, output
  `attn_out + ffn_out`).
- Loop pass p≥1 message states are exactly
  `[norm(out11_{p−1}), norm(out17_{p−1})]` (`bank = blocks[2:]`,
  `bank_out = pass output`); every pass restarts from `prelude_out`.
- MoE `exp_probs_b` bias is added to **sigmoid probs** (not logits) for top-k
  selection only; weights use unbiased probs: `p_e/Σp * 8`.

---

## 1. Sources

Pinned `70138320ccbce7c21f6a59cb34c2d01f786dbbbe`; file list + URLs in
`SOURCES.md`. b8d32 originals in `tools/ref/femto_oracle_work/b8d32/`; full
master tarball `tools/ref/femto_oracle_work/llama-70138320….tar.gz`, patched
tree `tools/ref/femto_oracle_work/llama_src/`. HF: `thinkingmachines/Inkling-2-Mini`
(`inkling2_loop`), `Inkling-2-Small`; no `femto-mini` model on HF.

---

## 2. PTQ1_0 (ggml type 143) — exact

`ggml/src/ggml-common.h:313-320`, `ggml/src/ggml-quants.c:2502-2605`,
`ggml/src/ggml-cpu/quants.c:34,524+`, `ggml/src/ggml.c:945-951`.

Block = 128 weights = 28 bytes: `uint8_t qs[24]` (5 trits/byte base-3),
`uint8_t qh[2]` (4 trits/byte base-3), `ggml_half d` (fp16, = amax of the 128
weights; `d=amax`, `id=1/d`; no other scale). Value = `(xi−1)*d`,
`xi=round(x/d)+1 ∈ {0,1,2}` (`lroundf`, half away from zero). Row size =
`ceil(n/128)*28`; groups along input dim.

**Packing (quantizer; first element = most significant base-3 digit):**
- `qs[0..15]` (`c=16` stage, `j=0`): for `m=0..15`, byte `qs[m]` encodes
  elements `m + 16n`, `n=0..4` (`{m, m+16, m+32, m+48, m+64}`); `n=0` MSB.
- `qs[16..23]` (`c=8` stage, `j=16`): for `m=0..7`, byte encodes `80 + m + 8n`,
  `n=0..4`; `n=0` MSB.
- `qh[h]` (`h=0,1`): encodes `120 + h + 2m`, `m=0..3`; `m=0` MSB; **extra ×3
  shift** before scaling.
- byte = `ceil(q*256/243) = (q*256+242)/243`; for qs `q = Σ xi_n 3^{4−n}`
  (0..242 → byte 0..255); for qh `q = 3·Σ xi_m 3^{3−m}` (0..240 → byte 0..253).
  (The `c=32` stage in `ptq1_0_stages={32,16,8}` never runs since `32 > 24`.)

**Dequant (exact C):**
```
pow3[6] = {1,3,9,27,81,243};
for each 128-block: d = fp16_to_fp32(block.d);
  qs stage c=16, j=0 : for n=0..4: for m=0..15: q=(uint8)(qs[m]*pow3[n]); xi=(q*3)>>8; out[m+16n]=(xi-1)*d
  qs stage c=8,  j=16: for n=0..4: for m=0..7 : q=(uint8)(qs[16+m]*pow3[n]); xi=(q*3)>>8; out[80+m+8n]=(xi-1)*d
  qh:                  for n=0..3: for h=0..1 : q=(uint8)(qh[h]*pow3[n]); xi=(q*3)>>8; out[120+h+2n]=(xi-1)*d
```
The `uint8_t` truncation of `byte*pow3[n]` is **essential**; `(xi−1)` maps
0,1,2 → −1,0,+1. Roundtrip verified for all digit tuples (`ref_golden.py`).
Golden blocks (hex = `qs|qh|d`) in `golden_ptq1_prism.txt`: e.g. all-zero →
`8080…80`(24) `7f7f` `0000`; `A` → `3295bf3fbb3295bf3fbb3295bf3fbb3212a2b036e512a2b0505c003c`
(d=1.0, dequant `-1,0,+1,-1,+1,-1,0,+1,…`); `B` (d=0.375) → `45d3cf7a…`; `D`
(d=0.300048828125) → `bb3194…`. `max|dequant − trit·d| == 0` for all.

Used for `ffn_gate_up_exps.weight` `[2304,2304,128]` and
`ffn_down_exps.weight` `[1152,2304,128]`, all 24 layers; expert = `ne2` slice;
blocks along input. No Vulkan/CUDA PTQ1_0 kernel in upstream llama.cpp; the
PrismML fork's Vulkan PTQ1_0 shaders exist (no Inkling/32-wide FWHT) — see
`scan_femto_prior.md` (round 117).

---

## 3. Prism Hadamard fold — exact

`src/llama-model.cpp:2229-2567`, `src/llama-impl.h:57-75`,
`src/llama-graph.cpp:1839-1868,1919-1951,2935-2945`.

**H:** `H_n[r][c] = (popcount(r & c) & 1) ? −1/√n : +1/√n` (rows=out, cols=in;
`src/llama-model.cpp:2487-2499`; symmetric, `H²=I`), applied to **contiguous
blocks of n along `ne0`** (the input dim), blocks independent.
`axis=input-last-dimension`, `transform=normalized-sylvester-walsh-hadamard`.
Equivalent FWHT: `y = H_n x` (standard butterfly, `H[i][j]=(−1)^popcount(i&j)`).

**D:** explicit ±1 sign vector per input width, split by `sign_widths`:
`1152 = values[0:1152]` (ffn_down inputs), `2304 = values[1152:3456]`
(attn q/k/v/gate/**rel**, ffn_gate_up, output), `3072 = values[3456:6528]`
(attn_output inputs); total 6528.

**Forward:** `x' = H_block(D ⊙ x)` — **signs first, then H**
(`graph.cpp:1862-1865`), cached per `(input, rotation)`; every folded weight's
matmul reads it via `build_lora_mm`/`build_lora_mm_id` → `build_hadamard_input`
(`graph.cpp:1839-1868,1919-1923,2009`).
**Stored weight:** ggml `[ne0=in, ne1=out]`, `y[o]=Σ_i W_f[i,o]·x'[i]`; each
input-major column `w_o` is stored as `w_f = H_block(D ⊙ w_o)` (same
sign-then-H on `ne0`); row-major: `W_f = W·D·H`.
**Embedding inverse:** `token_embd` rows are latent `z`; after lookup
`x = D ⊙ (H_256 z)` — **H first, then signs** (`graph.cpp:2935-2944`), then
`rms_norm(x, token_embd_norm, 1e-6)`. Inverse of `H(D·)` is `D(H·)`.
**Output head:** `output.weight` is folded normally (`x'=H_256(D_2304 x)`,
`y = W_f x'`), not tied (`tied_output=false`, output.weight present);
softcap then slice to 200058.

**Per-weight block sizes** (`weight_names` / `weight_block_sizes` parallel,
193 each, sorted by name `blk.0, blk.1, blk.10, …, blk.9, output.weight`):
- per layer: `attn_gate 256`, `attn_k 256`, `attn_output 1024`, `attn_q 256`,
  `attn_rel 256`, `attn_v 256`, `ffn_gate_up_exps 256`, `ffn_down_exps 32`
- `output.weight 256`; `inverse_weight_names=["token_embd.weight"]` → inverse
  block 256. Count 24×8+1 = 193.

**Patch (`oracle_patch.diff`: `llama-arch.h`, `llama-arch.cpp`,
`llama-model.cpp`):** add KV `prism.hadamard.weight_block_sizes`; read
optional array, require `len == len(weight_names)`, per-weight power-of-2;
skip global divisibility for `sign_widths` when per-weight sizes present;
whitelist `inkling2`/`inkling2_loop`; add `attn_rel` to foldable kinds; store
`weight_blocks[name] = w_block`. `load_tensors_hadamard` already validates
`ne0 % block == 0` and looks signs up by `ne0`; `attn_rel` flows through
`build_lora_mm` unchanged. No other source change needed.

Golden prism vectors (`golden_ptq1_prism.txt`, real signs, `x[i]=((i*37%101)−50)*0.125`):
`fw 1152/32`: y[0:8]=`-0.265165 -2.032932 +1.193243 -0.574524 -1.811961 +2.430680 -1.502602 +2.740039`, sum `-114.551299`, l2 `123.704916`;
`fw 2304/256`: `+2.882812 +11.304688 +1.304688 -3.804688 -0.835938 +1.648438 -2.132812 -0.679688`, sum `80`, l2 `174.940749`;
`fw 3072/1024`: `+1.273438 +1.335938 -0.234375 -5.187500 -6.289062 +7.945312 -1.640625 -1.171875`, sum `-444`, l2 `202.053520`;
inverse 2304/256: `D(H z)` returns `x` exactly, back[0:8]=`-6.25 -1.625 3.0 -5.0 -0.375 4.25 -3.75 0.875`.
(signs[1152][0:8]=`1,-1,-1,1,1,1,-1,1`; signs[2304][0:8]=`-1,1,1,1,-1,-1,1,1`; signs[3072][0:8]=`1,-1,1,-1,1,1,-1,-1`).

---

## 4. `inkling2_loop` forward graph — exact

Shapes: `n_embd=2304`, `n_head=24`, `n_head_kv=8`, `head_dim=128` (K and V),
`n_ff=1152`, `n_expert=128`, top-8, `n_layer=24`, `vocab_padded=201024`,
`vocab_unpadded=200058`, `n_rel=16`, `rel_extent=1024`, `n_swa=1024`,
SWA pattern `[T,T,T,T,T,F]×4` (full layers 5,11,17,23), `attn_res_block_size=6`,
`n_conv=4`, `qk_clip=22.6274166`, `rel_clip=8.0`, `log_scale_floor=8192`,
`log_scale_alpha=0.1`, `situ_beta=4.0`, `situ_linear_beta=25.0`,
`expert_weights_scale=8.0`, `softcap=30.0`, `eps=1e-6`, router eps `1e-20`,
loop `start=6, end=18, count=3, gate_rank=64`.

Names: `blk.<phys>.<name>.weight` (or `.bias` for `exp_probs_b`); non-block:
`token_embd.weight`, `token_embd_norm.weight`, `output.weight`,
`output_norm.weight`, `output_res_query.weight`.
Per layer: `attn_q [2304,3072]`, `attn_k [2304,1024]`, `attn_v [2304,1024]`,
`attn_output [3072,2304]`, `attn_gate [2304,3072]`, `attn_rel [2304,384]`,
`attn_q_clip [128,24]`, `attn_rel_clip [16,24]`, `attn_rel_bias [16,1024]`,
`attn_sink_proj [2304,24]` BF16, `attn_k_conv [4,1024]`, `attn_v_conv [4,1024]`,
`attn_post_conv [4,2304]`, `ffn_post_conv [4,2304]`, `attn_norm [2304]` (SWA) or
`attn_q_inp_norm/attn_k_inp_norm/attn_v_inp_norm [2304]` + `attn_k_conv_proj/
attn_v_conv_proj [2304,32]` BF16 (full), `attn_res_query [2304, 1|3]` (layers
1..23; 1=SWA, 3=full), `ffn_res_query [2304]`, `ffn_norm [2304]`,
`ffn_gate_inp [2304,128]`, `exp_probs_b.bias [128]`, `ffn_gate_up_exps
[2304,2304,128]` PTQ1_0, `ffn_down_exps [1152,2304,128]` PTQ1_0.
Loop tensors (phys 6..17): `loop_msg_query [2304,4]`; for `c ∈ {q,k,v,ffn}`:
`loop_<c>_ctrl_down [4608,64]`, `_ctrl_gain [64,2304]`, `_ctrl_forget [64,2304]`
(F32).

Norm: `rms_norm(x,w,eps)=x/√(mean(x²)+eps)·w` over 2304 (per token).

### 4.1 Cache slots
`n_slot = 24 + (3−1)·12 = 48`. Slots: 0..5 prelude, 6..17 core pass0,
18..29 core pass1, 30..41 core pass2, 42..47 postlude; slot for core phys `ip`
in pass `p`: `il = ip` (p=0), `24+(p−1)*12+(ip−6)` (p≥1); `layer_phys(slot) =
slot<24 ? slot : 6+(slot−24)%12`. **Each slot has its own KV and conv state**;
weights shared with physical layer. Every token writes all 48 slots in graph
order 0..47.

### 4.2 Loop schedule (`inkling2-loop.cpp:76-123`)
```
cur = token_embd[tok]; cur = D(H_256 cur); cur = rms_norm(cur, tok_norm, 1e-6)
blocks = []
for il in 0..5: cur = layer(slot=il, ip=il, cur, blocks, msgs=None)
prelude_out = cur; prelude_blocks = blocks      # = [emb]
for pass in 0..2:
    if pass > 0:
        bank     = blocks[1 + len(prelude_blocks):]   # = blocks[2:] = [out11_{pass-1}]
        bank_out = cur                                # = out17_{pass-1}
        cur      = prelude_out                        # every pass restarts from prelude output
        blocks   = prelude_blocks                     # [emb]
    for ip in 6..17:
        slot = il(pass, ip)
        if pass == 0: cur = layer(slot, ip, cur, blocks, None)
        else:
            msg = mix(bank, bank_out, loop[ip-6].msg_query)   # 4 queries
            cur = layer(slot, ip, cur, blocks, msg, &loop[ip-6])
for il in 18..23: cur = layer(slot=il, ip=il, cur, blocks, None)
```
- After prelude `blocks=[emb]`; after a core pass `blocks=[emb, out5,
  out11_pass]` (pushes at ip=6, ip=12), so `bank=[out11_pass]`,
  `bank_out=out17_pass`; message states = `[norm(out11_{p−1}),
  norm(out17_{p−1})]` for every core layer of pass p≥1. `out5` is not in the
  bank. After postlude: `blocks=[emb, out5, out11_p2, out17_p2]`.
- `msg[ctrl]` = query `ctrl` output; order `Q,K,V,FFN` (`models.h:2750`).
- `mix(blocks, cur, queries)`: states = `[rms_norm(blocks[-1]), …,
  rms_norm(blocks[0]), rms_norm(cur)]` (unweighted RMSNorm, eps 1e-6);
  `scores = q·state/√2304`; softmax over states; `out[q] = Σ_s p_s·state_s`.
  `attn_res_query` has 1 (SWA) or 3 (full: Q,K,V) rows; `ffn_res_query` 1;
  `output_res_query` 1; `loop_msg_query` 4. Layer 0 has no `attn_res_query`.

### 4.3 `build_layer(il, ip, x, blocks, msgs?, loop?)` (`inkling2.cpp:326-473`)
`is_swa = pattern[ip]`; `phys = layer_phys(il)`; `kv_dim = 1024`.
1. `inpSA = x`.
2. Attention inputs: if `phys > 0`: `mixed = mix(blocks, x, attn_res_query)`;
   `inputs[0]=mixed[0]`; SWA: `inputs[1]=inputs[2]=mixed[0]`; full:
   `inputs[1]=mixed[1]`, `inputs[2]=mixed[2]`. Else (layer 0) all = x.
3. If `msgs` (pass≥1): `inputs[j] = control(inputs[j], msgs[j], ctrl=j)`,
   j=0,1,2 (Q,K,V), **before** norms.
4. Norms (rms_norm eps 1e-6):
   SWA: `in0=rms_norm(inputs[0],attn_norm)`; if msgs also `in1=rms_norm(inputs[1])`,
   `in2=rms_norm(inputs[2])`, else `in1=in2=in0`.
   full: `in0=rms_norm(inputs[0],attn_q_inp_norm)`,
   `in1=rms_norm(inputs[1],attn_k_inp_norm)`,
   `in2=rms_norm(inputs[2],attn_v_inp_norm)`.
5. `Q = Wq·in0` → `[3072]` (flat `h*128+d`); `K = conv(Wk·in1, attn_k_conv,
   offset 0, dyn = full ? attn_k_conv_proj·in1 : none)`;
   `V = conv(Wv·in2, attn_v_conv, offset 1024, dyn = full ? attn_v_conv_proj·in2 : none)`;
   `R = Wrel·in0` → `[384]` (flat `h*16+r`). All four projections folded.
6. `Q = clip(Q, attn_q_clip[128,24], 22.6274166)`;
   `K = clip(K, none, 22.6274166)`; `V = rms_norm(V, 1e-6)` per head (128 dims);
   `R = clip(R, attn_rel_clip[16,24], 8.0)`.
   `clip(x,s,t)`: `z=x*s` (per-channel), over each head's `dim` values:
   `t·z/max(‖z‖₂,t)` (ggml `l2_norm(x,t)*t`, norm over `ne0` only).
7. Full layers only: `Q *= τ(pos)`, `R *= τ(pos)`,
   `τ = 1 + 0.1·ln(max(1,(pos+1)/8192))` (τ=1 for pos<8192).
8. `sinks[h] = Σ_i attn_sink_proj[i,h]·in0[i]` → `[24]` (per token).
9. `bias_out[dist,h] = Σ_{r=0..15} attn_rel_bias[r,dist]·R[r,h]`; bias table
   `[16,1024]` padded to `[16,1025]` with row **dist=1024 = 0**;
   `bias = bias_out − sinks` (broadcast over dist).
10. Attention (per query token at pos p; head h uses kv head `kh=h/3`):
    allowed keys: causal (`pos(k) ≤ p`); if SWA also `p−pos(k) ≤ 1023`
    (window 1024, inclusive of current; mask is `p1−p0 >= n_swa`); for full any
    prior key. `d = p−pos(k)`; `idx = d if 0≤d<1024 else 1024`.
    `s_j = (Q_h·K_kh)/√128 + bias_out[idx,h]`; masked keys −∞.
    `p_j = exp(s_j) / (exp(sink_h) + Σ_j exp(s_j))` (implemented as subtract
    sink from all logits + extra logit 0). `O_h = Σ_j p_j·V_kh,j`.
    Output head-major `[128,24]` (flat `h*128+d`).
11. `attn = O * sigmoid(W_gate·in0)` elementwise (`[3072]`).
12. `attn_out = conv(Wo·attn, attn_post_conv, offset 2048, no dyn)`; `Wo`
    `[3072,2304]`, folded block 1024 / signs 3072; conv channels 2304.
13. Residual / bank:
    `if ip % 6 == 0: blocks.push_back(inpSA); cur = attn_out` (**no add**)
    `else: cur = inpSA + attn_out`.
14. `ffn_inp = cur`.
15. `cur = mix(blocks, cur, ffn_res_query)[0]`; if msgs: `cur = control(cur,
    msgs[3], ctrl=FFN)`; `cur = rms_norm(cur, ffn_norm)`.
16. MoE → `[2304]` (§4.5).
17. `ffn_out = conv(MoE_out, ffn_post_conv, offset 4352, no dyn)`; channels 2304.
18. return `ffn_inp + ffn_out`.

### 4.4 `control` (`inkling2.cpp:286-301`)
```
a = rms_norm(x, 1e-6); b = rms_norm(msg, 1e-6)       # separately, unweighted
z = [a; b]                                            # [4608]
gate = W_down[c]·z                                    # [64]
gain = tanh(W_gain[c]·gate); forget = tanh(W_forget[c]·gate)   # [2304]
out = x − forget·x + gain·msg  = (1−forget)·x + gain·msg
```
`ctrl` names `q,k,v,ffn` (0..3); `W_down` `[4608,64]`, `W_gain`/`W_forget`
`[64,2304]`, F32, not folded.

### 4.5 MoE (`llama-graph.cpp:2436-2856`; `inkling2.cpp:450-463`)
```
logits[e] = W_gate_inp·x        # [128], F32, not folded
probs = sigmoid(logits)
sel   = probs + exp_probs_b     # bias on PROBS (router_bias_on_logits=false)
top   = top-8 by sel (descending)
w     = probs[top]; w /= (Σw + 1e-20); w *= 8.0      # norm_w, route_scale=8
gate|up = W_gate_up_exps[expert]·x                   # [2304]: first 1152 = gate, next 1152 = up
h     = [beta·tanh(g/beta)·sigmoid(g)] · [lb·tanh(u/lb)]   # SiTU, beta=4, lb=25
y_e   = W_down_exps[expert]·h                        # [1152] -> [2304]
out   = Σ_{e∈top} w_e · y_e
```
`ffn_gate_up_exps` folded block 256 / signs 2304; `ffn_down_exps` block 32 /
signs 1152 (`h` transformed `H_32(D_1152 ⊙ h)`; gate_up input `H_256(D_2304 ⊙ x)`).

### 4.6 Short convolution (`inkling2.cpp:231-283`; `ggml-cpu/ops.cpp:10074-10130`)
Per slot, per channel c; state[slot][c] holds 3 floats `[x_{t-3}, x_{t-2},
x_{t-1}]` (chronological, oldest first); `cur` = current input `x_t`.
```
w = [state[0], state[1], state[2], cur[c]]            # w[0]=x_{t-3}, w[3]=x_t
conv = w[0]*weight[0,c] + w[1]*weight[1,c] + w[2]*weight[2,c] + w[3]*weight[3,c]
if dynamic:  h = c / 128   # 8 heads x 128 ch for K/V
             conv += dyn[0,h]*w[3] + dyn[1,h]*w[2] + dyn[2,h]*w[1] + dyn[3,h]*w[0]
out[c] = (cur[c] + conv) / sqrt((dynamic ? 2 : 1)*4 + 1)   # /3 or /√5
state[c] = [w[1], w[2], w[3]]                         # [t-2, t-1, t]
```
- `weight` `[n_conv=4, C]` flat `c*4 + tap`; `weight[0]` oldest.
- dynamic only full-layer K (input `in1`) and V (input `in2`): `dyn = W_conv_proj
  · input` → `[32]` flat `lag + 4*head` (`head=0..7`, `lag=0..3`); `dyn[lag,h]`
  multiplies `x_{t−lag}`. **No normalization of dynamic taps.**
- offsets/channels: K `0..1023`; V `1024..2047`; attn_post `2048..4351`;
  ffn_post `4352..6655`; `n_sconv_channels=6656`.
- `weight` names: `attn_k_conv`/`attn_v_conv` `[4,1024]`, `attn_post_conv`/
  `ffn_post_conv` `[4,2304]`. State zero at sequence start.

### 4.7 Embedding / output
`x = token_embd[tok]` → `D(H_256 z)` → `rms_norm(tok_norm)`; layers; output:
`mix(blocks, cur, output_res_query)[0]` → `rms_norm(output_norm)` →
`logits = output.weight_f · H_256(D_2304 x)` → `[201024]` → `30·tanh(x/30)` →
slice `[0:200058]`.

### 4.8 KV / mask details
Hybrid ISWA cache: base (full) + SWA caches; SWA layers use SWA cache (last 1024
positions; mask for `p1−p0 ≥ 1024`), full layers base cache. 48 slots, each K/V
`[128,8]` per token, default f16. Relative index per `(query i, cell j)`:
`distance=pos_i−pos_j`; `idx = distance if 0≤distance<1024 else 1024`; empty
cells → 1024; row 1024 is zero. Sink contributes `exp(sink)` to the softmax
denominator for every query (even if no key valid). 8 full slots = 4 physical
full layers + repeats of 11,17; `--ctx` only affects those.

Constants: `n_sconv_channels = 2·1024 + 2·2304 = 6656`.

---

## 5. Tokenizer / chat template

`src/llama-vocab.cpp`: `pre=="inkling2"` (`:3013-3020`) → `pre_type=GPT4O`,
`special_bos_id=NULL`, `clean_spaces=false`, **`ignore_merges=true`**. GPT4O
regex (`:677-695`): `o200k_words | \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n/]* |
\s*[\r\n]+ | \s+(?!\S) | \s+` over GPT-2 byte-level text (same as llama4).
`ignore_merges` (`:1048-1052`): a pre-tokenized word that is exactly a vocab
token string is emitted directly; otherwise normal GPT-2 BPE. Control tokens
(type 3) split by exact string before pretokenization. No BOS
(`add_bos=false`). EOS=EOT=200006; padding=199999. EOG caveat §0.5.
`eos`/`eot` 200006 `<|content_model_end_sampling|>`; `<|end_message|>`=200010;
`<|message_user|>`=200000, `<|message_model|>`=200001, `<|message_system|>`=200002,
`<|content_text|>`=200004, `<|content_image|>`=200005, `<|content_thinking|>`=200008,
`<|endoftext|>`=199999.

**Chat template** (`chat_template.jinja`, 6868 B; for `messages=[{role:user,
content:"..."}]`, no tools, effort default 0.9):
```
<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>What is the capital of France?<|end_message|>
```
No trailing assistant header; assistant generates `<|message_model|>` then
`<|content_thinking|>…<|end_message|>` and/or `<|content_text|>…<|end_message|>`,
ending with 200006. Tools: prepend `<|message_system|>tool_declare<|content_xml|>[json]<|end_message|>`
(JSON `sort_keys=true,separators=(",",":")`) after effort block; tool calls
`<|message_model|>NAME<|content_invoke_tool_json|>{"name":…,"args":{…}}<|end_message|>`.
`reasoning_effort` map: none 0, minimal 0.1, low 0.2, medium 0.7, high 0.9,
xhigh/max 0.99.

Tokenizer ids (oracle `llama-tokenize`; full list in `oracle_tokenizer.txt`):
`"The capital of France is"` → `[371,151451,149879,151194,149884]`;
`"Hello, world!"` → `[32269,11,150770,0]`; `"The quick brown fox jumps over the
lazy dog."` → `[371,157021,161319,220,32329,160581,82,150053,149876,161703,153350,13]`;
`"Hello"` → `[32269]`; `<|message_user|><|content_text|>Hello<|end_message|>` →
`[200000,200004,32269,200010]`; chat prompt ids
`[200002,200004,34182,279,154554,150628,25,220,15,13,24,200010,200000,200004,1775,149884,149876,151451,149879,151194,30,200010]`
(“Thinking effort level: 0.9” → `Think`+`ing` 34182,279 — good ignore_merges
probe); numbers `"200058 1234567890 3.14159"` → `[68058,101750,220,70904,81554,91927,15,220,18,13,73388,69022]`;
unicode `"café naïve 日本語 🚀"` → `café`=85593, ` na`=149946, `ï`=5169, `ve`=290,
` `=220, `日本`=90626, `語`=22912, `🚀`=108185.

---

## 6. Oracle build / run

- Tree: `tools/ref/femto_oracle_work/llama_src` = master `70138320` +
  `oracle_patch.diff`; build `build_oracle.bat` →
  `tools/ref/femto_oracle_work/llama_build/bin/{llama-completion,llama-tokenize,
  llama-perplexity,llama-bench}.exe` (CPU-only, MSVC; `-DGGML_CUDA=OFF
  -DGGML_VULKAN=OFF -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DLLAMA_BUILD_TOOLS=ON
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_CURL=OFF`). `llama-cli` is gated behind
  `LLAMA_BUILD_SERVER=ON` in master; `llama-completion -no-cnv` is the
  equivalent generation CLI and is what the oracle uses. **Always `-no-cnv`**
  (without it: conversation mode → crash exit −1073740791).
- Wrapper `oracle_dump.exe <model> "<prompt>" <n_gen> <prefix>` (source
  `oracle_dump.cpp`; PATH incl. `llama_build/bin`): tokenizes
  (`add_special=false, parse_special=true`), prefills prompt with logits for
  every position, dumps full f32 logits after the last prompt token to
  `<prefix>_step0.f32` (200058 LE f32, **post-softcap**), rolls out greedy
  tokens (raw argmax; no penalties/filters). `oracle_probe.exe <model>
  "<prompt>" "<regex,...>"` dumps stats+hash+first-8 for named tensors.
- `llama-completion` invocation used for run 1:
  `-m S:\qwen4\femto-mini-1.0_26B.gguf -p "The capital of France is" -n 8 --temp 0 -t 16 -c 2048 -s 0 -no-cnv`
  (pass `-c`; without it the 1M context key could allocate huge full KV;
  tokenizer-only runs print `n_ctx_train (0)` — harmless).
- Hash in reports = FNV-1a 64 (`offset=1469598103934665603`, prime
  `1099511628211`) over raw f32 bytes in order. Post-softcap → pre-softcap =
  `30·atanh(y/30)` for |y|<30.

---

## 7. Captured oracle outputs (`tools/ref/femto_upstream/`)

| file | content |
|---|---|
| `oracle_logits_prompt1.txt` + `_step0.f32` | `"The capital of France is"`: ids, per-position top-5, step0 top-32 + full f32, greedy |
| `oracle_logits_hello.txt` + `_step0.f32` | `"Hello"`: same + 16 greedy ids |
| `oracle_chat.txt` + `_step0.f32` | chat prompt ids + 24 greedy ids (thinking first) |
| `oracle_longctx.txt` + `_step0.f32` | 1441-token prompt, per-position top-5 for every position, step0, 8 greedy |
| `oracle_probe_prompt1.txt` | 378-tensor layer-by-layer reference (all 48 slots × R/Q/K/V/ffn_inp/ffn_out/l_out + 40 attn_out + result_norm/result_output) |
| `oracle_tokenizer.txt` | tokenizer ids for ~14 probes |
| `golden_ptq1_prism.txt` | PTQ1_0 raw blocks + prism forward/inverse golden |
| `oracle_greedy_run1.txt` | full `llama-completion` log for prompt1 |
| `oracle_patch.diff` | 95-line diff vs master |
| helpers | `oracle_dump.cpp`, `oracle_probe.cpp`, `ref_golden.py`, `compare_logits.py`, `probe_diff.py` in `tools/ref/femto_oracle_work/` |

**Prompt1** `"The capital of France is"`: `PROMPT_IDS 371 151451 149879 151194 149884`;
step0 `hash=8746e3529816b46b`, min −9.791664, max 27.064117, mean 3.002717;
top `152717 ' Paris' +27.064117`, `167815 ' ________' +25.940147`,
`151015 ' called' +25.590546`, `149881 ' in' +25.570385`,
`151107 ' ____' +25.433868`, `145038 '...' +25.366817`, `149878 ' a' +25.311714`,
`25 ':' +25.079634`, `149876 ' the' +24.987005`, `154706 ' located' +24.822599`.
Greedy 8: `[152717, 13, 68014, 371, 151451, 149879, 151194, 149884]` =
`' Paris' '.' '\n\n' 'The' ' capital' ' of' ' France' ' is'`; margins per step
1.12, 1.95, 0.66, 0.59, 2.94, 3.45, 0.86, 4.18 (comfortable).

**Hello** `"Hello"`: `PROMPT_IDS 32269`; step0 `hash=9da3f92f1ea76502`,
min −5.172584, max 26.495670, mean 7.174634; top `11 ',' +26.495670`,
`0 '!' +24.896732`, `13 '.' +24.190353`, `220 ' ' +24.101013`,
`156558 ' everyone' +24.026154`. Greedy 16:
`[11, 149904, 150087, 153221, 149882, 150643, 149878, 220, 18, 35, 150212, 149879, 149878, 220, 18, 35]`
= `, I am trying to create a 3D model of a 3D`. **Tiny margins** at gen1
(0.141), gen2 (0.062: 150087 vs 23064), gen14 (0.068) → numerically different
references can flip; do not judge by deep ids.

**Chat**: ids above; greedy 24 =
`[200001, 200008, 371, 150409, 171960, 149878, 150744, 151231, 1355, 150377, 25, 150721, 149884, 149876, 151451, 149879, 151194, 30, 170289, 150893, 13, 170289, 151791, 150845]`
= `<|message_model|><|content_thinking|>The user asks a simple factual question: What is the capital of France? Need answer. Need ensure correct`;
margins small at gen18 (0.137), gen20 (0.774), gen22 (0.036).

**Longctx** (`"The quick brown fox jumps over the lazy dog. "` ×120 = **1441
tokens**): step0 (pos1440) `hash=0e2459a4a8f0bf3a`, min −6.064470, max 21.037531,
mean 5.618027; top `1377 +21.037531` (U+00A0), `48641 'Lorem' +19.134523`,
`16 '1' +18.958803`, `68619 +18.555107`, `17 '2' +18.353823`; greedy
`[1377,68014,1377,68014,1377,68014,1377,68014]`; gen1 margin 0.310. Position
anchors: `pos1023 hash=633656541d287808` top `32329 'fox' +24.848454`;
`pos1024 hash=151a1b075dd1698e` top `160581 ' jump' +27.036304` (first position
where full-layer key 0 has `dist=1024` → zero bias row, and SWA dropped key 0);
`pos1025 hash=07724c8d1997b052` top `82 's' +29.627510`; `pos1439
hash=c09d7d1d3df15018` top `149917 ' The' +27.876514`. First mismatch at
pos1024 ⇒ rel-bias index/zero-row; at ≤1023 ⇒ SWA window (`dist ≤ 1023`).

**Probe** (`oracle_probe_prompt1.txt`): name = `Qcur|Kcur|Vcur|Rcur|attn_out|
ffn_inp|ffn_out|l_out` + `-<slot>`; `attn_out` only for non-block-start slots
{0,6,12,18,24,30,36,42} (there the attention-conv tensor is named `ffn_inp`);
`result_norm`, `result_output` (all 5 prompt tokens; stats/hashes over all
tokens; first-8 values = token 0). Anchors: `Rcur-0 hash=5f89d9da93e6242c`,
`Qcur-0 hash=49aaf440008240a9`, `Kcur-0 hash=5bb5ce5ceb55d74f`,
`Vcur-0 hash=609884ec29eba6cc`, `ffn_inp-0 hash=46b317150106d583`,
`ffn_out-0 hash=6ad24740d8e75ebb`, `l_out-0 hash=7e072881353c3e82` (v0 0.2509),
`attn_out-1 hash=922937cd6bbf7c11`, `l_out-1 hash=24f86c9d795de211`,
`Rcur-6 hash=74200d8bfc89378c`, `Qcur-6 hash=ace1901da70ffb4a`,
`Qcur-18 hash=346df36edcf84c45`, `ffn_inp-18 hash=7eb78ba8061259d0`,
`l_out-18 hash=af658446c95d81ad`, `Qcur-19 hash=9d0db83905186ed0`,
`result_norm hash=9a4bae0bb131276d`, `result_output hash=a58d6bbf6c3960c4`.
Use `probe_diff.py <candidate> [oracle_probe_prompt1.txt]` to list largest
l2-relative differences; `compare_logits.py <candidate.f32>` for step0.

---

## 8. Caveats / remaining uncertainties

1. Oracle PTQ1_0 uses q8_0 activations (weights exact) → ~0.01–0.2 logit noise
   vs f32; `"Hello"`/chat/longctx tight margins may flip. Judge by logit
   vector/top-k; prompt1 ids are robust.
2. `.f32` dumps are post-softcap; hash = FNV-1a over f32 bits.
3. Routing tie-breaks / expert-selection float order not verified (margins
   usually wide); could add a `cb` hook if a mismatch appears.
4. >2048 ctx, chunked/streaming decode, KV rollback/snapshots not exercised by
   the oracle. Chat template's `tojson` kwargs / template context not exercised
   beyond a plain user message.
5. No upstream commit/PR for `weight_block_sizes`; oracle is a locally patched
   master, not an official build. `n_ctx_train` only populated when hparams
   load; pass `-c` explicitly.
6. `llama-cli` not built (needs `LLAMA_BUILD_SERVER=ON`); use
   `llama-completion -no-cnv` / `oracle_dump.exe`.
