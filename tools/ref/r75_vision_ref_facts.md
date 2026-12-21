# R75 vision reference facts — Muse-Glimmer-1.5 (mmproj) for inferdna2

Date: 2026-12-21. Author: vision-ref. Scope: reference data + implementable facts for the
Muse-Glimmer-1.5 vision tower; no crate sources / docs / round handoffs / existing r72 artifacts
modified; only `tools/ref/r75_vision*` written. All CPU, `-dev none -ngl 0 --no-mmproj-offload`.

Sources read (primary): `tools/ref/r72_vision_src/master/` (llama.cpp master mtmd:
`tools_mtmd_models_muse-glimmer.cpp`, `tools_mtmd_mtmd-graph.cpp`, `tools_mtmd_mtmd-subcontext.cpp`,
`tools_mtmd_mtmd-image.cpp`, `tools_mtmd_mtmd-model.cpp`, `tools_mtmd_mtmd.cpp`,
`tools_mtmd_mtmd-helper.cpp`, `conversion_muse_glimmer.py`), `tools/ref/r72_vision_src/hf/`
(`modeling_muse_glimmer.py`, `image_processing_muse_glimmer.py`, `processing_muse_glimmer.py`,
`vision_utils.py`, `config.json`, `chat_template.jinja`), plus fetched-at-tag b13565 (commit
223a76a1f): `common/debug.cpp` (dump format), `common/chat.cpp`, `common/common.h`,
`ggml/src/ggml-cpu/ops.cpp` (`ggml_compute_forward_upscale_f32`). Saved locally:
`r75_vision_ggml_cpu_ops.cpp`, `r75_vision_chat.cpp`, `r75_vision_common.h`.

**Important**: b13565's binary is at commit `223a76a1f`; the master sources in `r72_vision_src/master/`
are newer. Everything below marked "verified" was checked against the b13565 dumps; the rest is
source-derived (not run) and flagged where uncertain.

> **Round-76 correction (non-square):** the `nout` column in
> `r75_vision_preproc_vectors.txt` and the "896x448: n_out=16*8=128" note in §7 are wrong by 4×
> (the script computed `(merged_grid/2)^2` instead of the pixel-shuffle over the 14px patch
> grid). Actual `n_out = (patch_grid_w/2)*(patch_grid_h/2) = (W/28)*(H/28)` = number of merged
> cells: 896×896 → 1024, **896×448 → 512**, 64×64 → 9. This matches the 896² dump
> (`projected {6656,1024}`) and a round-76 b13565 896×448 run (encode 21.9 s, 8-gen output
> ` to=self<|message|>We need to answer:` identical to inferdna2's 512-embedding run, prompt 681
> tokens = 169 text/date + 512 image). `ntok` in that table is the merged-cell count (512 for
> 896×448), not the image-token count; the two are equal.

---

## 0. TL;DR for implementers

- 896x896 image → 4096 patches (64x64) → 50 ViT layers → pixel-shuffle ×2 → **1024 tokens × 6144** →
  adapter 6144→4096→4096→6656 → **1024 × 6656** image embeddings.
- ggml reference graph = exactly 1794 nodes; run `tools/ref/r72_vision_llama/b13565/llama-mtmd-debug.exe`
  `-m <text> --mmproj <mmproj> -t 16 -dev none -ngl 0 --no-mmproj-offload -p encode -n 896 --image gray|cb|red`.
- **The encode dumps are NOT full arrays.** `common_debug_cb_eval` (b13565 `common/debug.cpp`) prints
  for every graph node: header with op/shape, then a **corner sample** (first 3 + last 3 along
  ne0/ne1/ne2; **all** ne3 slices, not truncated), then `sum`. Example: `{1536,4096,1,1}` prints 6
  channels × 6 tokens; `{64,64,1,1536}` (conv output) prints all 1536 channels × 6x6 spatial corner.
  `sum` is a naive f32 accumulation over the whole tensor (measured bias ~0.2–0.5 %) — sanity check
  only. Corner values are printed `%12.4f` → exact to 5e-5.
- **Consequence**: usable for numeric comparison at the 6x6x6 corners of every intermediate tensor +
  coarse sums, not for full-array max-abs. For 896x896, the dumped token corners
  (0,1,2,4093,4094,4095) are all fixed points of the window permutation, so the dump does **not**
  validate `sp_perm`; it does validate patch-embed, pos-embed, per-layer flow, pixel-shuffle corners
  and the final `encoder_out`/`projected` corners.
- Two real HF-vs-llama.cpp deviations found & verified:
  1. **pos-emb resample**: llama.cpp b13565 = **border clamp / replicate**; HF = **zero pad**.
     At target (0,0), dump pos = `base[0,0]`; HF formula gives `0.5625*base[0,0]`. Use border clamp
     for parity with the b13565 dumps/llama.cpp. (Only target index 0 and 63 on each axis differ;
     252 of 4096 tokens for 896x896.)
  2. **smart_resize exact ties** (square input with size not multiple of 28): llama.cpp deterministically
     picks **larger token count**; HF's `min()` over a Python `set` is set-iteration-order dependent
     (32→28 vs 56; 128→112 vs 140; 64/100/384/512 happen to agree on ceil). Use llama.cpp's rule.
- `-p preproc` in b13565 prints **no values** at all (stdout 0 bytes; only 2 stderr log lines); it did
  run the preprocessor. `-p encode` only accepts the fixed pattern names (`white black gray red green
  blue cb rainbow`) — a PNG path is rejected, so custom-image encode dumps are not available from this
  tool. Custom-image validation must go through end-to-end text or an inferdna2 debug dump.

---

## 1. Reference runs performed (all exit 0)

`tools/ref/r72_vision_llama/b13565/llama-mtmd-debug.exe -m <text.gguf> --mmproj <mmproj> -t 16 -dev none -ngl 0 --no-mmproj-offload -p encode -n 896 --image X`:

| image | log base (`tools/ref/r75_vision_ref_*`) | wall | dump |
|---|---|---|---|
| gray (0.5 raw) | `encode_gray_896.out.txt` / `.err.txt` / `.status.txt` | 91.6 s | 6,157,448 B, 90,688 lines, 1794 nodes |
| cb (0/1 checker) | `encode_cb_896.*` | 94.0 s | 6,157,421 B, 90,688 lines |
| red (R=1) | `encode_red_896.*` | 99.1 s | 6,155,944 B, 90,688 lines |
| gray, 8 threads | `encode_gray_896_t8.*` | 106.6 s | same 6,157,448 B (identical text; default `-t` is 8) |

- Encode runs used `-t 16`; total ≈ 82–89 s = ~10 s load + ~72–79 s encode incl. debug callback/printing
  (no-callback encode in the caption run was **45.5–45.6 s**).
- Raw patterns go in as **raw f32**, not normalized: gray = 0.5 everywhere, red = (R=1,G=0,B=0),
  cb = 1 where `(x+y)%2==0` else 0. `mtmd_debug_encode_image` bypasses preprocessing: it builds an HWC
  f32 buffer `[R,G,B]` per pixel and the graph converts it to CHW planar. To reproduce a dump in
  inferdna2, feed the same f32 values **directly** to the patch-embed conv (skip /255 and (x-0.5)/0.5).
- `-p preproc -n 896 --image gray` (`r75_vision_ref_preproc_gray_896.*`): exit 0, 11.4 s, **stdout 0 B**,
  stderr 707 B (only `Running preprocessing pass` / `Input image ...`). `mtmd_debug_preprocess_image`
  in master only LOG_INFs `preprocessed image to batch_f32 with N entries` / `entry i has nx=.. ny=..`;
  b13565 emits none of those. Not usable for pixel comparisons.

Capture command template (helper `tools/ref/r75_vision_run.py <name> <timeout_s> -- <exe> args...`):
it runs from the workspace root, writes UTF-8 `.out.txt`/`.err.txt`/`.status.txt`; b13565 stderr is
UTF-8, stdout plain UTF-8 (CRLF).

### 1.1 Dump format (exact)

For each node:
```
common_debug_cb_eval: <name right-aligned 24> = (<type>) <op10>(<src0>{ne..}, <src1>{ne..}) = {ne0, ne1, ne2, ne3}
    [
        [
            [      v0,       v1,       v2,    ...,    v_{n-3},    v_{n-2},    v_{n-1}  ],
            ... rows ...
        ],
    ]
    sum = <f32>
```
`common_debug_print_tensor(data, type, ne, nb, n=3, ...)`:
- for i0 (ne0): first 3, `..., `, last 3 if `ne0 > 6`; else all;
- for i1, i2: same (first 3 / last 3) if `>6`;
- for i3: **every slice** (never truncated), and each i3 block repeats the same `sum`; `sum` is over all
  elements computed sequentially in f32.
Example spans: `after_posemb` = 13 lines; `v.position_embd` base = 59 lines (6×6 of 32×32);
conv0 output `{64,64,1,1536}` = 18,433 lines (all 1536 channel slices × 6×6 spatial corner);
`projected` = 13 lines (6 channels × 6 tokens). Full node list: `python tools/ref/r75_vision_analyze.py --list`.

### 1.2 Graph node map (same 1794 nodes in all three dumps)

| idx | name / op | shape (ggml ne) | meaning |
|---|---|---|---|
| 0 | `node_0` IM2COL(w0, inp_raw) | {588,64,64,1} f16 | im2col of 14×14×3 patches, 64×64, **F16 output** |
| 1 | `(reshaped)` | {588,4096} f16 | |
| 2 | `v.patch_embd.weight (reshaped)` | {588,1536} | w0 as [588,out]; **w0 = v.patch_embd.weight**, w1 = `.1` |
| 3 | `node_3` MUL_MAT | {4096,1536} f32 | conv0 = im2col·w0 |
| 4 | `(reshaped)` | {64,64,1,1536} f32 | **conv0 output**: ne0=w, ne1=h, ne3=oc (all 1536 channels dumped) |
| 7,10,11 | same for `v.patch_embd.weight.1` | {64,64,1,1536} | **conv1 output** |
| 14 | `node_14` ADD | {64,64,1536,1} f32 | conv0+conv1, [w,h,c] (only 6 channels dumped) |
| 15–17 | reshape/transpose/cont | {1536,4096} | x = [C, n_tok], token = h*64 + w (raster) |
| 18 | `v.position_embd.weight (reshaped)` | {1536,32,32} | base table, memory `[h_base*32+w_base][c]` |
| 19 | permute(2,0,1,3) | {32,32,1536} | |
| 20 | `node_20` UPSCALE (BILINEAR, no antialias) | {64,64,1536} | **pos resampled**: ne0=target w, ne1=target h |
| 21–22 | permute/cont | {1536,4096} | |
| 23 | `after_posemb` ADD | {1536,4096} | x = conv0+conv1+pos |
| 24 | `after_sp_perm` GET_ROWS(x, sp_perm) | {1536,4096} | window-permuted order |
| 25–27 | reshape, NORM, `norm_w` MUL | | `pre_ln`: LN → ×`v.pre_ln.weight` → +`v.pre_ln.bias` |
| — | per layer N=0..49 | | `layer_inp_normed-N` (LN1), `Qcur-N`,`Kcur-N`,`Vcur-N` {96,16,4096}, `Qcur_pos-N`,`Kcur_pos-N`, `attn_out-N`, `ffn_inp-N`, `ffn_inp_normed-N` (LN2), `ffn_up-N` {8960,4096}, `ffn_up_b-N`, `ffn_gelu_erf-N`, `ffn_down-N` {1536,4096}, `ffn_out-N`, `layer_out-N`; `norm_w-N`/`norm_b-N` ×2 per layer; `kqv_out-N` |
| — | `after_inv_perm` GET_ROWS(..., inv_perm) | {1536,4096} | raster order |
| — | `encoder_out` | {6144,1024} f32 | after pixel-shuffle |
| 1793 | `projected` MUL_MAT(mm.2, ...) | {6656,1024} f32 | final projected embeddings (before weightless RMSNorm) |

Per-layer tensors `{1536,4096}` dump 6 channels × tokens {0,1,2,4093,4094,4095}; Q/K/V `{96,16,4096}`
dump 6 dims × 6 heads × same 6 tokens; `ffn_up`/`ffn_gelu_erf` `{8960,4096}` dump 6 of 8960 × 6 tokens.

**Numeric verification** (`tools/ref/r75_vision_verify.py`, `r75_vision_verify_conv.py`; output saved
in `r75_vision_ref_verify_gray.txt`):
- base table: memory index = `h_base*32 + w_base`; dump vs GGUF corners max diff **5.0e-5**.
- resample: ggml border-clamp formula vs dump max diff **5.0e-5**; HF zero-pad formula max diff **0.0487**
  (fails). `pos(0,0,1534)`: dump `-0.1113`; `base[0,0,1534]=-0.111328`; border `-0.111328`; HF zero-pad
  `0.5625*base = -0.062622`.
- `after_posemb = conv0+conv1+pos`: max diff **8.5e-5**.
- patch-embed kernel: gray/red/cb, all 1536 channels, conv0 & conv1: max |dump − expected| = **5.0e-5**;
  flipped-kh alternative on cb differs by **0.70/0.75** → kernel orientation is confirmed.
- sums: e.g. gray conv0 dump `-441590.125` vs f64 expected `-442538.6` (+0.21 %); node_14
  `-690828.75` vs `-690500.0`; `encoder_out` sum `1732.081299`, `projected` sum `25426.587891`,
  `after_posemb` `-595567.0625`, `after_sp_perm` `-595541.125`, `pre_ln` `-29285.2969`.
  Do not compare sums tighter than ~0.5 %; use corners.
- 896x896 token corners are fixed points of `sp_perm` (2×2 windows of 32×32 for a 64×64 grid):
  permuted p ∈ {0,1,2,4093,4094,4095} → same raster token. Window order is therefore **not** validated
  by the dump; it must be checked through per-layer/attention values or end-to-end output.

---

## 2. Preprocessing (mtmd `mtmd_image_preprocessor_muse_glimmer`)

1. Decode image to RGB u8 (`do_convert_rgb`); no alpha handling concerns.
2. **smart_resize**: `patch_hw = patch_size * n_merge = 28`; default `max_tokens = 1024`
   (`image_max_pixels = 1024*28² = 802816`; hparams `set_limit_image_tokens(1, 4096)` then
   `set_default_max_tokens(32*32)`; `--image-max-tokens N` raises to N ≤ 4096; warning in log:
   "image max tokens is capped to 1024 by default, the model supports up to 4096").
   Given source W,H:
   ```
   i_nph = H/28; i_npw = W/28; ratio = i_npw/i_nph   (1.0 if i_nph==0)
   if i_nph*i_npw > max_tokens: i_nph = sqrt(max_tokens/ratio); i_npw = i_nph*ratio
   candidates = {floor,ceil}(i_nph) × {floor,ceil}(i_npw) with nph,npw ≥ 1 and nph*npw ≤ max_tokens
   d = |nph/npw - H/W|;  pick min d;  TIE -> larger nph*npw   (llama.cpp)
   if no candidate: nph=max(1,round(i_nph)), npw=max(1,round(i_npw))
   target = (npw*28, nph*28)  # width, height in pixels
   ```
   Test vectors (`tools/ref/r75_vision_preproc_vectors.py`): table W×H → target, grid_w×grid_h,
   n_tokens, n_out:
   - 896×896 → 896×896, 32×32, 1024, 256
   - 896×448 → 896×448, 32×16, 512, 128; 448×896 → 448×896, 16×32, 512, 128
   - 64×64 → 84×84, 3×3, 9, 1 (HF tie: also 3×3)
   - 32×32 → **56×56, 2×2**; HF gives 28×28, 1×1 (set order)
   - 128×128 → **140×140, 5×5**; HF gives 112×112, 4×4
   - 100×100 → 112×112, 4×4 (both); 512×512 → 532×532, 19×19 (both);
     384×384 → 392×392, 14×14 (both); 1024×768 → 1008×756, 36×27, 972, 234;
     640×480 → 644×476, 23×17, 391, 88; 1000×1000 → 896×896 (cap), 32×32;
     1500×500 → 1512×504, 54×18? (grid_w=54,grid_h=18), 972, 243; 1×1 → 28×28, 1×1 (n_out=0 —
     edge case: 1×1 patch cannot be pixel-shuffled; llama.cpp would fail the `%2==0` assert).
   - Note `d` is computed with `H/W` (not `W/H`); both are equivalent for ordering.
3. **Resize**: stretch to target (W,H), **no padding, no crop**. llama.cpp uses Pillow-compatible
   separable Lanczos (`RESIZE_ALGO_LANCZOS`, support 3.0, `sinc(x)*sinc(x/3)` for |x|<3; antialias
   widening when downscaling: `filterscale = max(1, in/out)`, `support = 3*filterscale`,
   `center=(i+0.5)*in/out`, 22-bit fixed-point weights, u8 in → u8 out, H pass then V pass with u8
   clipping). If source size == target (e.g. 896×896) it is a byte copy. HF does torchvision
   `resize(..., resample=LANCZOS, antialias=True)` on float tensors — for non-896 inputs the two
   implementations may differ by small rounding; mirror llama.cpp/Pillow for parity with dumps.
4. **Normalize**: u8 → f32 `/255`, then `(x - 0.5)/0.5` per channel (`clip.vision.image_mean/std =
   [0.5,0.5,0.5]` in mmproj). Then HWC→CHW planar `[3,H,W]` for `inp_raw`; conv sees R=c0, G=c1, B=c2.
5. **Patchify order**: raster h-major, w fastest: token `t = h*grid_w + w`,
   `grid_w = W/14`, `grid_h = H/14`; `n_patches = grid_w*grid_h`; `n_out = (grid_w/2)*(grid_h/2)`
   (asserts grid_w, grid_h divisible by 2; no padding for odd sizes).
6. **Temporal=2**: HF duplicates each patch into 2 temporal slabs (`(t,c,kh,kw)` flat, t outer, c
   next) for the Conv3d. llama.cpp does not duplicate: it applies `conv2d(w0, img) + conv2d(w1, img)`
   on the single image (exact for stills; for video frame pairs, w0 gets frame0 and w1 frame1).
   `w0 = v.patch_embd.weight`, `w1 = v.patch_embd.weight.1`.
7. No image mean/std *tensors* in mmproj — only the metadata arrays `clip.vision.image_mean/std`
   (all 0.5).

---

## 3. Patch embedding

- GGUF tensors: `v.patch_embd.weight` and `v.patch_embd.weight.1`, each ggml ne `{14,14,3,1536}`,
  **F16**, 1,806,336 B. Torch/HF layout: `W_t[oc, ic, kh, kw]` = `[1536,3,14,14]`
  (`GGUFReader .data` is `(1536,3,14,14)`); GGUF ne order is `[kw, kh, ic, oc]`, memory index
  `((oc*3 + ic)*14 + kh)*14 + kw`.
- Mapping (verified): `out[oc, h, w] = Σ_{ic=0..2, kh=0..13, kw=0..13} W[oc, ic, kh, kw] *
  img[ic, 14*h+kh, 14*w+kw]`, i.e. **kw is x, kh is y, no flip**; w0 and w1 are summed.
  Equivalently fold `Wf = W0 + W1` and do one conv, since both act on the same input; fp rounding
  differs only in last bits (b13565 does two convs then adds).
- ggml implementation: `ggml_conv_2d` → IM2COL (output **F16**; im2col column layout
  `ic*KH*KW + kh*KW + kw`, `{588, OW, OH, 1}`) → MUL_MAT with w reshaped `{588,1536}`; the conv
  result is materialised as `[w, h, 1, oc]` then permuted to `[w, h, oc, 1]`, added and transposed to
  `[oc, n_tok]`. For inferdna2 a plain im2col+GEMM f32 reproduces it.
- Conv is not `build_mm`, so no `GGML_PREC_BF16` on it. Our check: per-channel values match an f64
  reference to ≤5e-5 (the print resolution) on all three patterns → no visible precision loss.
- `after_posemb` = conv0+conv1 + pos (f32). Node_14 corners (6 channels) and after_posemb are
  consistent to 8.5e-5.

---

## 4. Position embedding

- Tensor `v.position_embd.weight`: ggml ne `{1536,1024}` **F32**, 6,291,456 B; torch/HF layout
  `[1024,1536]`; memory: row `t = h_base*32 + w_base` (`h_base` slow/ne2, `w_base` fast/ne1),
  `[h_base][w_base][c]`. Base grid **32×32**.
- Graph 1.5: `pos = reshape(pos_embd, 1536, 32, 32)` → permute so dims are `[fast=w_base, slow=h_base, C]`
  → `ggml_interpolate(pos, gw, gh, 1536, 1, BILINEAR)` (1.5: `pos_w_out = n_patches_x = gw`,
  `pos_h_out = n_patches_y = gh`; 1.0 swapped them, `swap_pos_wh = proj_type == MUSE_GLIMMER`) →
  permute back → `[C, n_tok]`.
- So for target grid (gw, gh): **base fast (w) axis → target width gw; base slow (h) axis → target
  height gh. Token (h,w) reads base at (w target fast, h target slow) = memory `[h][w]`; no swap in
  1.5.** (The r72 report's "token (h,w) reads base at (w,h)" is a naming artifact of the base axes;
  the implementable statement is: memory `[h_base*32 + w_base]`, target `w` resamples the fast axis,
  target `h` resamples the slow axis.)
- **Resample kernel (verified)**: `ggml_compute_forward_upscale_f32`, `GGML_SCALE_MODE_BILINEAR`
  (no antialias), `pixel_offset=0.5`, `sf0=64/32=2`:
  ```
  x = (i + 0.5)*32/gw - 0.5; x0=floor(x); x1=x0+1
  x0=clamp(x0,0,31); x1=clamp(x1,0,31); dx=clamp(x - x0_after_clamp, 0, 1)
  out[i] = a*(1-dx)*(1-dy) + b*dx*(1-dy) + c*(1-dx)*dy + d*dx*dy   (a=base[x0,y0] ...)
  ```
  This is **border replication** (clamp), NOT zero padding. For 896x896: target 0 → base 0 with
  weight 1.0; target 63 → base 31. HF's `_interpolation_axis_taps_weights(..., padding="zeros")`
  (and `F.grid_sample(padding_mode="zeros")`) instead zeroes out-of-range taps: target 0 → 0.75×base[0]
  per axis (0.5625 at the corner), target 63 → 0.75×base[31]. Verified against dump: border formula
  5e-5, zero-pad 4.9e-2. **Decide**: use border clamp for b13565 parity; use zero-pad only if aiming
  at HF reference fidelity (the HF comment says the original reference used grid_sample zeros).
- Token order: raster `t = h*gw + w`; `after_posemb` columns follow raster.
- 896x448 / 448x896: base fast axis 32→gw (32 or 16), slow 32→gh (16 or 32); token (h,w) as above.
  HF's non-square path calls `get_vision_interpolation_indices_and_weights(grid_thw[:, [0,2,1]], ...)`
  with `spatial_merge_size=1`; its row/col decomposition appears inconsistent with raster token order
  for W≠H — only square is exercised locally; treat llama.cpp's mapping as authoritative.

---

## 5. Window permutation, pos_w/pos_h, mask

- `pgrid = sqrt(position_embeddings.ne[1]) = 32`; **window = 32×32 patches = 448×448 px**
  (HF `window_size = pos_emb_height*patch_size = 448`; `vit_merger_window_size = 448//1//14 = 32`).
  For 896×896: `nwin_h = nwin_w = 2` → 2×2 windows of 1024 tokens each (32×32 patches = 1024), 4096 total.
- `sp_perm` (applied after pos-emb add, before LN pre; LN is tokenwise so order doesn't matter):
  ```
  for wy in 0..nwin_h-1: for wx in 0..nwin_w-1:
      for hh in 0..31: for ww in 0..31:
          gy = wy*32+hh; gx = wx*32+ww
          if gy < gh and gx < gw: sp_perm.push(gy*gw + gx)     # raster index
  ```
  `nwin_h = ceil(gh/32)`, `nwin_w = ceil(gw/32)`. Windows row-major (wy outer, wx inner), patches
  row-major within window (hh outer, ww inner); out-of-range patches skipped (windows at right/bottom
  edges can be smaller; e.g. 50×50 grid → sizes 1024, 576, 576, 324).
  For 64×64: `sp_perm[0:4]=[0,1,2,3]`, `sp_perm[1024:1028]=[32,33,34,35]`, `sp_perm[-4:]=[4092..4095]`.
  `inv_perm[sp_perm[i]] = i`.
- **RoPE positions** (1-indexed, in permuted order):
  `orig = sp_perm[i]; pos_w[i] = (orig % gw) + 1; pos_h[i] = (orig / gw) + 1`
  (i.e. w+1, h+1). HF: `position_ids = [hpos, wpos]` raster, `.flip(-1)+1` → `[w+1, h+1]`, then indexed
  by `window_index`.
- **Mask** (sparse/window layers): block-diagonal 0 inside each window, `-INFINITY` elsewhere, in
  permuted order; `sp_mask[(off+a)*n_tok + (off+b)] = 0` for a,b in window of length s, off += s.
  Global layers: no mask (all-to-all). Non-causal everywhere.
  Note b13565 runs with **flash attention enabled** for the vision graph (log: "warmup: flash
  attention is enabled"): `ggml_flash_attn_ext(q f32, k f16, v f16, mask f16, scale=1/sqrt(96))`,
  F32 accumulators; K/V are cast to F16 before attention. A manual f32/f16 attention path will differ
  slightly; `attn_out-N`, `layer_out-N` corners/sums are the reference for tuning tolerance.
- Layer type predicate: `is_global = (il == 49) || ((il+1) % 4 == 0)` → global at
  il ∈ {3,7,11,...,47,49} (13 global), other 37 window. Matches HF `vision_config.layer_types`
  (window,window,window,full repeating; index 49 = full) and `muse_glimmer_sparse_factor=4`.

---

## 6. ViT block (50 layers)

Per layer `il` (all tensors in `v.blk.<il>.*`):
```
h = x
t = LayerNorm(h; v.blk.il.ln1.weight/bias, eps=1e-5)
q = t @ Wq^T + bq ; k = t @ Wk^T + bk ; v = t @ Wv^T + bv      (1536→1536, separate, biases)
q,k: 2D RoPE (below); v untouched
16 heads × 96; scale = 1/sqrt(96) = 0.10206207; non-causal softmax (window mask or full)
a = attn_out @ Wo^T + bo (1536→1536 + bias)
x = h + a
t2 = LayerNorm(x; ln2.weight/bias, eps=1e-5)
f = GELU_erf(t2 @ Wup^T + bup)  (1536→8960 + bias); GELU = 0.5*x*(1+erf(x/sqrt(2)))
f = f @ Wdown^T + bdown        (8960→1536 + bias)
x = x + f
```
No QK-norm, no sinks, no gate, no layer scale, no post-norm, no biases on any projection besides the
listed ones. LN = standard LayerNorm over the 1536 channels per token: mean, biased variance (/1536),
`(x-mean)/sqrt(var+eps)*w + b`, `eps = clip.vision.attention.layer_norm_epsilon = 1e-5`
(HF `LayerNorm(1536, eps=1e-5)`). All matmuls F16 weights × F32 activations (or F16); `ffn_up.weight`
GGUF `{1536,8960}` = torch `[8960,1536]`; `ffn_down.weight` GGUF `{8960,1536}` = torch `[1536,8960]`.
`GGML_PREC_BF16` is set on every `build_mm` result in the Muse vision graph (`mtmd_graph_muse_glimmer::build_mm`);
on CPU only flash-attn explicitly routes it to F32 accumulators — effect on CPU mul_mat not verified,
but our corner checks of flow (conv) show no large loss. Treat as "f16 weights, f32/f16 matmul, exact
bit parity not expected".

### 2D RoPE (verified algebraically from HF + conversion + ggml rope)

- GGUF Q/K weights and biases are already **un-permuted** from HF `rotate_half` layout into ggml
  **NORM/interleaved** layout by `_unpermute_for_rope` in `conversion_muse_glimmer.py`:
  for a weight `[dim, ...]`, `view(n_heads, 2, dim/heads/2, ...).transpose(1,2).reshape(...)`, i.e. per
  head rows `[0..95] → [0,48,1,49,...,47,95]`; same for biases. `v` and `o` untouched.
  **Reading the GGUF directly: no permutation needed** — just apply the pair formula below to the
  stored rows.
- Per head dim 96, pairs are **adjacent** `(2j, 2j+1)` (NORM):
  - dims `0..47` (j=0..23): `theta_j = pos_w * 10000^(-j/24)`, `inv_freq[j] = 10000^(-2j/48)`
  - dims `48..95` (j=0..23): `theta_j = pos_h * 10000^(-j/24)`
  - `out[2j] = x[2j]*cos(theta_j) - x[2j+1]*sin(theta_j)`;
    `out[2j+1] = x[2j+1]*cos(theta_j) + x[2j]*sin(theta_j)`
  - `pos_w = w+1` for dims 0..47, `pos_h = h+1` for dims 48..95 (both in window-permuted order).
- Equivalent HF view: `cos/sin = cat([freq, freq])` with `freq = [w_freqs(24), h_freqs(24)]`,
  pairs `(d, d+48)`; after unpermute these are the adjacent pairs above. ggml: first
  `ggml_rope_ext(n_dims=48, mode=NORM, base=10000)` with `pos_w`, then second with `n_dims=48,
  offset=48` with `pos_h` (`freq_scale_odd=1`, `interleave_freq=false`).
- `rope_theta = 10000` is hardcoded for Muse in mtmd (`hparams.rope_theta = 10000.0f`); not in mmproj
  metadata.

---

## 7. Unpermute, ln_post, pixel shuffle, adapter

1. After layer 49: `x = x[inv_perm]` (back to raster order `t = h*gw + w`).
2. `ln_post`: LayerNorm(1536, `v.post_ln.weight/bias`, eps=1e-5), tokenwise.
3. **Pixel shuffle** (factor `ds = n_merge = 2`):
   - `ds_perm`: for `oy in 0..gh/2-1`, `ox in 0..gw/2-1`, `ry in 0..1`, `rx in 0..1`:
     `push((oy*2+ry)*gw + (ox*2+rx))` → per output token `o = oy*(gw/2)+ox`, the 4 gathered rows are
     `s=0:(2oy,2ox) top-left, s=1:(2oy,2ox+1) top-right, s=2:(2oy+1,2ox) bottom-left, s=3:(2oy+1,2ox+1) bottom-right`.
   - `out[4*c + s, o] = x[c, src(o,s)]`, `c=0..1535`, `s=0..3` → channel index `k=4*c+s` (s fastest,
     hidden channel c outer). `encoder_out` shape `{6144, n_out}`, `n_out=(gw/2)*(gh/2)` = 1024 for 896².
     HF: `hidden_states[shuffle_index].view(-1, 4, 1536).permute(0,2,1).reshape(-1, 6144)` — same.
   - Output token order: raster over merged grid `o = oy*(gw/2)+ox` (row-major cells). For 896²: 32×32
     cells; corners dumped are o ∈ {0,1,2,1021,1022,1023}; channel corners k ∈ {0,1,2,6141,6142,6143}
     = (c=0,s=0,1,2) and (c=1535,s=1,2,3).
   - 896x448: `n_out = 16*8 = 128`; 448x896: `8*16 = 128`.
4. **Adapter + projection** (all bias-free, exact-erf GELU):
   `mm.0.weight` [in 6144 → out 4096] → GELU; `mm.1.weight` [4096→4096] → GELU;
   `mm.2.weight` [4096→6656] → `projected` `{6656, n_out}`. GGUF ne: mm.0 `{6144,4096}`,
   mm.1 `{4096,4096}`, mm.2 `{4096,6656}` F16; torch `[out,in]` = `(4096,6144)`, `(4096,4096)`,
   `(6656,4096)`. No biases. HF: `vision_adapter.fc1/fc2` with `ACT2FN["gelu"]` (erf), then
   `vision_projection`.
5. `projected` in the dump is **before** the weightless RMSNorm.
6. **Weightless RMSNorm** (eps = text `rms_norm_eps` = **1e-5**, config `text_config.rms_norm_eps`;
   `post_norm_eps=1e-8` is only for the text layers' post-attn/ffn norms):
   - HF `MuseGlimmerModel.perception_emb_norm = RMSNorm(eps=1e-5, with_scale=False)` applied to the
     projected `[n_out, 6656]` in `get_image_features`; HF text embeddings are also RMS-normalized
     (`MuseGlimmerTextNormedEmbedding`, eps 1e-5) and image rows are scattered into the same normed
     embedding tensor (via `masked_scatter` after the normed embedding; both go through an RMS norm
     with the same eps).
   - llama.cpp: not in the vision graph; folded into the text graph's first op
     (`inp_embd` → weightless RMSNorm over all input rows, text + image). This is why the dump's
     `projected` has no norm.
   - inferdna2: apply weightless RMSNorm(eps 1e-5) to the 6656-dim image vectors exactly once,
     consistent with the existing Muse text embedding norm (confirm the existing CPU backend uses
     eps 1e-5 — the r75_muse_flow note says weightless RMSNorm at embedding; verify eps there).
     Do not apply a second norm, and do not use a weighted RMSNorm.

---

## 8. Text splice / prompt structure / generation

Exact prompt for `r72_vision_test.png` + prompt
`What are the main colors in this image? Reply in one short sentence.` (b13565, `--jinja`, `-c 2048`,
no `--system-prompt`): full formatted prompt and token ids in `r75_vision_ref_gen_prompt.txt`;
raw verbose log `r75_vision_ref_gen_v.err.txt`.

- Template (`chat_template.jinja`): starts with `{{- bos_token -}}`, then always emits the template's
  **default system message** (no system prompt in the request): `You are an open source large language
  model trained by Meta Superintelligence Labs` / `Knowledge cutoff: 2026-02-28.` / `Current date:
  2026-12-21.` (dynamic `strftime_now`) / `Reasoning strength: 512.` (`reasoning_effort` default xhigh)
  / the `Use the appropriate recipient ... # Valid recipients: "self", "commentary", "user".` block.
  Then `<|start|>user<|message|>` + content + `<|eot|>`; generation prompt `<|start|>assistant`
  (no `<|message|>`, no `to=`).
- Escaping: `esc()` rewrites `<|`→`< |`, `<image>`→`< image>`, `<video>`→`< video>` in caller text;
  only structured image content parts produce `<|patch|>`. So a literal `<|patch|>` in user text is
  neutralised.
- llama.cpp `mtmd-cli --image` single-turn: prepends media marker `<__media__>` to `-p` before
  templating, so the image comes **before** the prompt text: content = `<__media__><prompt>`. The
  formatted chat is split on the marker; `<|image_start|>` is appended to the first text chunk and
  `<|image_end|>` starts the second chunk. So:
  ```
  [BOS 200000] + system text + <|start|>user<|message|> + <|image_start|> (200080)
  + 1024 × image embeddings (6656-dim, positions 150..1173)
  + <|image_end|> (200081) + "What are the main colors ... sentence." + <|eot|> (200008)
  + <|start|>assistant
  ```
  For this prompt: BOS+system+user prefix = 149 tokens + `<|image_start|>` at position **149**
  (chunk A = 150 positions 0..149); image rows positions **150..1173**; `<|image_end|>` at **1174**;
  prompt text + `<|eot|><|start|>assistant` = 18 tokens (1175..1192); **total prompt = 1193 tokens**
  (matches llama.cpp perf: `prompt eval ... / 1193 tokens`). The generated 16 tokens occupy
  positions 1193..1208. Prompt count is date-sensitive (the system prompt embeds the current date).
- Token ids: 200000 BOS `<|begin_of_text|>` (one BOS; template's `{{ bos_token }}` is stripped by
  chat.cpp when `add_bos`, then the tokenizer prepends it once; `tokenizer.ggml.add_bos_token=true`),
  200007 `<|eom|>`, 200008 `<|eot|>`, 200022 `<|start|>`, 200023 `<|message|>`, 200080
  `<|image_start|>`, 200081 `<|image_end|>`, 200082/200083 `<|vid_start|>/<|vid_end|>`, 200090
  `<|image|>` (unused), 200091 `<|video|>`, 200092 `<|patch|>` (HF placeholder; llama.cpp does NOT
  emit it in the text stream — it feeds image rows as embeddings; inferdna2's expansion may use
  200092 at the image positions, values there are overwritten by embeddings so the id is irrelevant).
- Image rows are fed as **embedding rows** (`batch.embd`) at sequential positions, not token ids;
  text model input norm applies to them like text. `<|image_start|>`/`<|image_end|>` are ordinary text
  tokens (token embeddings).
- HF equivalent: template with content parts `[image, text]` emits `<|patch|>` where the image part is;
  processor `replace_image_token` expands it to `<|image_start|>` + n_out×`<|patch|>` + `<|image_end|>`
  and `get_placeholder_mask` replaces the `n_out` `<|patch|>` embedding rows (200092) with the image
  vectors. Same order as llama.cpp when the image part precedes the text part.
- **Generation** (`r75_vision_ref_gen.*`, 16-thread, `-n 16 --temp 0 --top-k 1 --seed 1 --jinja -c 2048
  --no-warmup`, exit 0, **131.3 s** wall total, encode 45,627 ms): generated 16 tokens exactly:
  ```
   to=self<|message|>We need to answer: What are the main colors in this image
  ```
  (stdout raw: `\r\n to=self<|message|>We need to answer: What are the main colors in this image\r\n\r\n`;
  starts with a leading space; it is the beginning of `to=self` reasoning, cut at n=16). This is the
  deterministic greedy prefix to compare against.
- Verbose `-n 1` run (`r75_vision_ref_gen_v.*`): exit 0, 145.6 s; encode 45,507 ms; llama perf:
  prompt eval 138,959 ms / 1193 tokens (8.59 tok/s, 116.48 ms/token incl. image rows & prefill),
  generated ` to`. `-v` log also contains full model-load debug (all 810 mmproj tensor names/shapes/
  offsets at lines ~10454-11262, "graphs ... nodes = 1794", "Using specialized template: Muse Spark",
  formatted prompt, add_text segments, `encode: copying image 1/1 ...`, `output embedding shape
  [6656, 1024, 1]`, `decoding image batch 1/1, n_tokens_batch = 1024`).
- No `--logits`/`--dump-logits`/token-id output in `llama-mtmd-cli` (help has none); only generated
  text. `--verbose` does not print sampler token ids. To get token IDs for greedy parity, compare the
  first 16 generated tokens/text or build a logits dump in inferdna2.

---

## 9. mmproj tensor inventory

File `S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf`: GGUF v3, 810 tensors, 26 metadata keys,
alignment 32, data offset 46208, 3,670.9 MiB; F16 ×305 (3,838,255,104 B), F32 ×505 (10,872,832 B);
arch `clip`, `general.type=mmproj`. Full metadata/tensor list: `r72_vision_mmproj_gguf.txt` /
`r75_mmproj_gguf.txt`; **all 810 names, sizes, byte offsets, shapes (ggml ne order), types** extracted
from the b13565 verbose load log into `r75_vision_ref_mmproj_tensors_offsets.txt` (tab-separated;
`shape` is ggml ne, i.e. reversed vs torch for linear/conv weights).

Naming (ggml ne order; torch/HF layout in parentheses):
- `mm.0.weight` `{6144,4096}` F16 (torch 4096×6144); `mm.1.weight` `{4096,4096}`; `mm.2.weight`
  `{4096,6656}` (torch 6656×4096). No biases.
- `v.patch_embd.weight`, `v.patch_embd.weight.1`: `{14,14,3,1536}` F16 (torch 1536×3×14×14).
- `v.position_embd.weight`: `{1536,1024}` F32 (torch 1024×1536; row `h*32+w`).
- `v.pre_ln.{weight,bias}`, `v.post_ln.{weight,bias}`: `{1536}` F32.
- per `v.blk.<0..49>`: `attn_q/attn_k/attn_v/attn_out.weight` `{1536,1536}` F16 + `.bias` `{1536}` F32;
  `ffn_up.weight` `{1536,8960}` F16 + `.bias` `{8960}` F32; `ffn_down.weight` `{8960,1536}` F16 +
  `.bias` `{1536}` F32; `ln1.{weight,bias}`, `ln2.{weight,bias}` `{1536}` F32 (16 tensors × 50 = 800).
- Total: 800 + 3 + 2 + 4 + 1 = 810. No biases on mm.*; no separate q/k norm tensors; no class/register
  tokens; no mean/std tensors.
- `v.blk.<N>.attn_q.weight`/`attn_k.weight` (and their biases) are stored in ggml NORM/interleaved
  RoPE layout (converted from HF `rotate_half`); all others are plain HF layouts.

Metadata (`clip.vision.*`): `projection_dim=6656`, `image_size=896`, `patch_size=14`,
`embedding_length=1536`, `feed_forward_length=8960`, `block_count=50`, `attention.head_count=16`,
`image_mean=[0.5,0.5,0.5]`, `image_std=[0.5,0.5,0.5]`, `projector_type="muse-glimmer-1.5"`,
`attention.layer_norm_epsilon=1e-5`, `spatial_merge_size=2`; `has_vision_encoder=true`. Not stored:
`rope_theta` (hardcoded 10000), `sparse_factor` (hardcoded 4), `video_pool_factor` (1.5 → 2, only
video), temporal patch (hardcoded 2). Text model: 52 layers, hidden 6656, ffn 19968, 32 heads/2 KV,
head_dim 128, `rms_norm_eps=1e-5`, `post_norm_eps=1e-8`, `qk_scale_factor=3.87`,
`output_multiplier=0.19611613513818404`, `final_logit_softcapping=20`, sliding window 2048 (3 local +
1 full), layer_rope_theta 500000 on local layers, 0 (NoPE) on full layers; vocab 202048.

---

## 10. Uncertainties / things not verified

1. **Pos-emb padding**: llama.cpp border-clamp (verified against dump) vs HF zero-pad (what the HF
   comment says the reference does). This is a genuine upstream divergence. Pick per target: for
   matching the b13565 `encoder_out`/`projected` corners, use border clamp; for HF-exact reference,
   zero pad. Border tokens only (w=0, w=63, h=0, h=63 rows/cols for 896²).
2. **smart_resize ties**: follow llama.cpp's "larger token count" rule to match dumps/llama.cpp; HF
   `min()` over `set` is order-dependent and differs on e.g. 32×32, 128×128. Non-tie cases agree.
3. **Non-square images**: not exercised by any dump (debug tool is square-only). Pos-emb mapping from
   llama.cpp source (fast axis→gw, slow→gh, memory `[h][w]`); HF helper call looks inconsistent for
   W≠H. 896×448 (grid 32×16, 512 patches → 128 out tokens) and 448×896 should be tested end-to-end.
4. **Window order `sp_perm`** not validated by the 896² dump (corner tokens are fixed points). It is
   implemented per source; per-layer sums (`after_sp_perm` sum `-595541.125`, `layer_out-N` sums,
   `after_inv_perm` sum) change if the order is wrong, and so do the corners after attention.
5. **Attention numerics**: b13565 vision graph uses flash attention (f16 K/V, f16 mask, f32 accum);
   inferdna2 manual attention in f32/f16 will not match bit-exactly. Suggested tolerance from corner
   comparisons: per-layer thresholds to be measured; expect ~1e-3–1e-2 on f32 outputs if same math
   else visible through layer_out sums.
6. **Matmul precision**: `GGML_PREC_BF16` is set on `build_mm` vision ops; on CPU its effect on
   mul_mat was not isolated. Conv patch-embed matched f64 to print precision (5e-5); do not assume the
   1536×1536/1536×8960 GEMMs match f64 to 1e-5 — compare corners and see.
7. **HF-vs-llama.cpp resize** for non-896 sources: Pillow-compatible Lanczos-u8 (llama.cpp) vs
   torchvision float resize (HF); unverified difference. Mirror llama.cpp for parity.
8. **`-p encode` cannot take a real image**, and `-p preproc` prints no pixels; custom-image numeric
   comparison must be done via end-to-end text or an inferdna2-side dump of raw vit inputs. The three
   synthetic patterns are translation-invariant at the 14px grid, so they do **not** validate spatial
   token order / pos map in the patch embed — only kernel layout/orientation and per-channel values.
   Position map and `sp_perm` are validated only via the pos/intermediate/after_sp_perm corners and
   end-to-end output.
9. Video path (1.5: `video_pool_factor=2`, `<|vid_frame_separator|>`, frame timestamp metadata,
   `--audio` etc.) is out of scope and not probed.
10. `pre_ln` sum property: `sum(pre_ln)` = `-29285.297`; naive `4096*sum(pre_ln.bias)` is 140655 —
    not a useful check (LN mean-0 is per-token before affine; dump sum is naive f32). Skip.
11. Prompt token count depends on current date (`strftime_now`) and `reasoning_effort` default xhigh
    (512); 1193 was measured on 2026-12-21. If inferdna2 hardcodes a date/system prompt, counts differ.
12. llama.cpp `mtmd-cli` injects the image at the media-marker position (before prompt text for
    `--image`); HF order follows content parts. For parity of a given prompt, place `<|image_start|>`
    where the image part is; the reference run has image before text.

---

## 11. Artifacts produced (`tools/ref/r75_vision*`)

Reference data:
- `r75_vision_ref_encode_gray_896.{out,err,status}.txt` — 6.16 MB encode dump (896² raw gray 0.5).
- `r75_vision_ref_encode_cb_896.{out,err,status}.txt`; `r75_vision_ref_encode_red_896.{out,err,status}.txt`.
- `r75_vision_ref_encode_gray_896_t8.{out,err,status}.txt` — 8-thread gray run (earlier; -t default).
- `r75_vision_ref_preproc_gray_896.{out,err,status}.txt` — preproc mode (empty stdout).
- `r75_vision_ref_gen.{out,err,status}.txt` — greedy `-n 16` caption run (131.3 s).
- `r75_vision_ref_gen_v.{out,err,status}.txt` — verbose `-n 1` run, 1.36 MB; contains the full
  formatted prompt, add_text/chunk logs, all 810 mmproj tensor load lines, perf counters.
- `r75_vision_ref_gen_prompt.txt` — exact formatted prompt, token ids/pieces, counts, position ranges.
- `r75_vision_ref_mmproj_tensors_offsets.txt` — 810 tensors: index, n_dims, name, size, offset, ggml
  shape, type.
- `r75_vision_ref_debug_help.{txt,err}` — b13565 `llama-mtmd-debug --help` (28 KB usage).
- `r75_vision_ref_verify_gray.txt` — output of numeric verification (corners, sums, checks).
- `r75_vision_ggml_cpu_ops.cpp`, `r75_vision_chat.cpp`, `r75_vision_common.h` — fetched b13565
  sources (upscale/chat/common.h).
Tools (my scripts; safe to rerun):
- `r75_vision_run.py` — time-boxed capture helper (UTF-8, cwd=workspace root).
- `r75_vision_parse.py` — parse debug dump → nodes {name,type,op,ne,vals,sums} (+JSON export).
- `r75_vision_analyze.py` — `--list/--grep/--dump/--range/--unique/--largest/--inputs` over a dump.
- `r75_vision_verify.py` — gray checks: base table, pos resample (border vs zero-pad), after_posemb,
  sp_perm, conv sums, pre_ln, corners; `r75_vision_verify_conv.py` — cb/red/gray kernel checks.
- `r75_vision_preproc_vectors.py` — smart_resize vectors + tie analysis.
- `r75_vision_prompt_count.py` — extract prompt from verbose log, tokenize via inferdna2, write prompt ref.

Reference corner values (336 values each; see `r75_vision_ref_verify_gray.txt`): `encoder_out`
channels {0,1,2,6141,6142,6143} × tokens {0,1,2,1021,1022,1023}; `projected` channels
{0,1,2,6653,6654,6655} × same tokens, plus sums. First few: `projected[c=0,tok=0..2] =
(0.1370, 4.2192, 7.3033)`, `projected[c=0,tok=1021..1023] = (0.3031, -0.9062, -7.2613)`;
`encoder_out` in the same file. Full intermediate corners for all 50 layers are in the three encode
`.out.txt` files (parse with `r75_vision_parse.py`).
