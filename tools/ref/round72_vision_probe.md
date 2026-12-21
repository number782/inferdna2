# Round 72 vision probe — Muse-Glimmer-1.5 vision (mmproj) for inferdna2

Date: 2026-12-21. Author: vision-probe (subagent).
Scope: determine what is needed to add Muse-Glimmer vision to inferdna2 and collect
reference evidence from local llama.cpp builds. No crate sources/docs/round handoffs modified.
All artifacts are `tools/ref/r72_vision*`.

## TL;DR

1. **Local build `tools/llama.cpp/b13413` (commit b8d32bd4f) CANNOT run the 1.5 mmproj.**
   It aborts in ~2.8 s with:
   `E mtmd_get_memory_usage: error: load_hparams: unknown projector type: muse-glimmer-1.5`
   `E Failed to load vision model from S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf`
   Its mtmd source has only `PROJECTOR_TYPE_MUSE_GLIMMER` mapped to `"muse-glimmer"` (1.0).
   The mmproj metadata is `clip.vision.projector_type = "muse-glimmer-1.5"` (1.5).
2. **Muse-Glimmer 1.5 is supported by llama.cpp master / release b13565** (`PROJECTOR_TYPE_MUSE_GLIMMER_1_5`
   → `"muse-glimmer-1.5"`). I downloaded the official CPU-only release
   (`llama-b13565-bin-win-cpu-x64.zip`, 27.7 MB, build 13565, commit 223a76a1f, version 1.2.0-dev)
   to `tools/ref/r72_vision_llama/b13565/` (no GPU used: `-dev none -ngl 0 --no-mmproj-offload`).
   With it, **Muse-Glimmer 1.5 vision works end-to-end on CPU**: the 1.5 mmproj and the 30B
   text model load, the 896x896 test image is encoded, and the model correctly describes the
   generated red/blue/white-stripe image (logs below).
3. The 1.0 vs 1.5 vision graph difference is small but **semantically important**:
   1.5's patch embedding is `conv2d(w0, x) + conv2d(w1, x)` (both `v.patch_embd.weight` and
   `v.patch_embd.weight.1` are applied and summed), and 1.5 does NOT swap the position-embedding
   W/H interpolation axes (only 1.0 did). Patching `projector_type` in a copy of the 1.5 mmproj
   to `"muse-glimmer"` and running b13413 would therefore use the wrong patch embedding
   (conv0 only) and is **not** a valid reference; use a build with 1.5 support (b13565) or
   implement the 1.5 path.
4. Reference facts needed for inferdna2 (all sourced from upstream llama.cpp master + the
   HuggingFace `meta-models/Muse-Glimmer-1.5-30B` processor/model code):
   - 896x896 image → **1024 image embeddings** (4096 ViT tokens → 2x2 pixel-shuffle), each 6656-dim.
   - Text sequence: `<|image_start|>` (200080) + 1024 image-embedding positions + `<|image_end|>`
     (200081); template emits one `<|patch|>` (200092) placeholder, HF processor expands it via
     `replace_image_token()`; `<|image|>` (200090) is unused by the template; `<|video|>` (200091)
     is for video.
   - The text model applies a **weight-less RMSNorm (eps 1e-5)** to the whole input embedding
     matrix (text embeddings AND injected image embeddings) as the first graph op; the vision
     projector output is also RMS-normalized in HF `perception_emb_norm`. In inferdna2 the
     Muse CPU backend already does "weightless RMSNorm" for token embeddings, so image vectors
     must go through the same norm before layer 0 (or feed the raw projected vector into the
     existing norm step).
   - The 1.5 vision tower is a 50-layer ViT (1536 wide, 16 heads x 96, 8960 FFN, exact-erf GELU,
     LayerNorm with bias, 2D RoPE on 48+48 dims, 32x32-patch window attention on 37 layers and
     global on 13 layers). Total ~1.9B params (F16/F32 mmproj, 3.67 GB).
5. CPU cost measured with b13565 (16 threads): ViT encode of 896x896 = **47–63 s**; full first
   run (load + encode + text prefill of 1024 image + ~60 text tokens + 20 decode tokens) =
   **225 s**. A second run with `-n 96` was killed after ~10 min during decode (partial output
   already contained the complete correct reasoning); Muse 30B text decode is slow on CPU
   (~1 tok/s order), so end-to-end vision generation is usable for short greedy checks but not
   fast.

## 1. Local b13413 build — exact failure

Command (logs `tools/ref/r72_vision_run1.out/.err`, status `r72_vision_run1.status`):

```powershell
tools\llama.cpp\b13413\llama-mtmd-cli.exe `
  -m 'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf' `
  --mmproj 'S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf' `
  --image tools\ref\r72_vision_test.png `
  -p "Describe the colors in this image in one short sentence." `
  -n 12 -c 2048 -t 16 -dev none -ngl 0 --no-mmproj-offload --no-warmup `
  --temp 0 --top-k 1 --seed 1 --jinja
```

Result: exit=1 in 2.8 s. Model/tokenizer load started (warnings about `<|message|>`/`<|start|>`
attributes), then:

```
E mtmd_get_memory_usage: error: load_hparams: unknown projector type: muse-glimmer-1.5
E mtmd_init_from_file: error: load_hparams: unknown projector type: muse-glimmer-1.5
E Failed to load vision model from S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf
```

`--help` is captured at `tools/ref/r72_vision_mtmd_help.txt` (mtmd-debug help at
`tools/ref/r72_vision_mtmd_debug_help.txt`). Relevant flags confirmed:
`-m`, `-mm/--mmproj`, `--image`, `-p`, `-n`, `-c`, `-t`, `-dev none`, `-ngl 0`,
`--no-mmproj-offload`, `--no-warmup`, `--temp 0`, `--top-k 1`, `--seed`, `--jinja`,
`--image-min-tokens`, `--image-max-tokens`, `--chat-template`, `--override-kv`.
Note: `--override-kv` does **not** reach `mtmd_init_from_file()` (mtmd opens the mmproj GGUF
itself), so it cannot fix the projector-type string.

Root cause: `tools/ref/r72_vision_src/tools_mtmd_mtmd-impl.h` from b8d32bd4f has
`{ PROJECTOR_TYPE_MUSE_GLIMMER, "muse-glimmer" }` only; `mtmd-model.cpp`
`load_hparams()` looks up `clip.projector_type` / `clip.vision.projector_type` and fails on
unknown strings. `mtmd.dll` in b13413 does contain `mtmd_graph_muse_glimmer` (1.0) symbols,
and `tools/ref/r72_vision_src/tools_mtmd_models_muse-glimmer.cpp` is the 1.0 graph.

## 2. Working reference run — b13565 CPU build

Downloaded `https://github.com/ggml-org/llama.cpp/releases/download/b13565/llama-b13565-bin-win-cpu-x64.zip`
into `tools/ref/r72_vision_llama/` (extracted `tools/ref/r72_vision_llama/b13565/`).
`llama-mtmd-cli.exe --version` → `1.2.0-dev (build 13565, commit 223a76a1f)`;
`mtmd.dll` contains `"muse-glimmer-1.5"`.

Run 1 (`r72_vision_run_b13565.{out,err,status}`, stdout decoded to
`r72_vision_run1_b13565.stdout.txt`):

```powershell
tools\ref\r72_vision_llama\b13565\llama-mtmd-cli.exe `
  -m 'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf' `
  --mmproj 'S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf' `
  --image tools\ref\r72_vision_test.png `
  -p "Describe the colors in this image in one short sentence." `
  -n 20 -c 2048 -t 16 -dev none -ngl 0 --no-mmproj-offload --no-warmup `
  --temp 0 --top-k 1 --seed 1 --jinja
```

exit=0, 225 s. Startup log (stderr):

```
W load_hparams: image max tokens is capped to 1024 by default, the model supports up to 4096
W load_hparams: use --image-max-tokens to raise it, this needs more memory
I main: loading model: S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf
I encoding mtmd batch, n_chunks = 1 (done = 1, total = 3)     [~68.8 s]
I mtmd batch encoding done in 63199 ms                        [~132.0 s]
```

Generated text (stdout, UTF-16 console output; n=20 cut mid-reasoning):

```
 to=self<|message|>We need to describe colors in this image in one short sentence.

Image: It appears
```

Run 2 (same, prompt "What are the main colors in this image? Reply in one short sentence.", `-n 96`,
logs `r72_vision_run2_b13565.{out,err,status}`, stdout `r72_vision_run2_b13565.stdout.txt`):
encoding done in 47445 ms; prefill + decode ran >9 min and was killed to respect the time-box.
The partial stdout flushed on kill already contains the complete correct visual reasoning
(test image = left half red, right half blue, white horizontal band through the middle):

```
 to=self<|message|>We need to answer: What are the main colors in this image? Reply in one short sentence.

Image: It shows red, blue, white. Top half: left red, right blue. Middle white horizontal stripe. Bottom half: left red, right blue.

Main colors: red, blue, and white.

Reply in one short sentence.

Probably: "The main colors are red, blue, and white."

That's one short sentence.
```

So: **vision works with b13565; model correctly grounds the generated red/blue/white image.**
The console output is UTF-16LE when redirected to a file; decode with `[Text.Encoding]::Unicode`.

Test images: `tools/ref/r72_vision_make_png.py` writes
`r72_vision_test.png` (896x896: left red/right blue + white middle band),
`r72_vision_test64.png` (64x64 same pattern), `r72_vision_test_circle.png` (blue bg, red square,
yellow dot), `r72_vision_test_wide.png` (896x448). Only `r72_vision_test.png` was used for the
two runs above.

## 3. mmproj GGUF facts (`r72_vision_mmproj_gguf.txt`, `r72_vision_inspect.txt`)

- 3,670.9 MiB, 810 tensors, 26 metadata keys, alignment 32, **data offset 46208**.
- Types: F16 ×305 (3,838,255,104 B), F32 ×505 (10,872,832 B). arch `clip`,
  `general.type=mmproj`, `general.size_label=1.9B`, `general.tags=["image-text-to-text"]`.
- Metadata: `clip.has_vision_encoder=true`, `projection_dim=6656`, `image_size=896`,
  `patch_size=14`, `embedding_length=1536`, `feed_forward_length=8960`, `block_count=50`,
  `attention.head_count=16`, `image_mean=[0.5,0.5,0.5]`, `image_std=[0.5,0.5,0.5]`,
  `projector_type="muse-glimmer-1.5"`, `attention.layer_norm_epsilon=1e-5`,
  `spatial_merge_size=2`.
- Tensor inventory (all tensors are either `mm.*`, `v.blk.<0..49>.*`, or the 7 below):
  - `mm.0.weight [6144,4096] F16` (fc1, 6144→4096), `mm.1.weight [4096,4096] F16` (fc2),
    `mm.2.weight [4096,6656] F16` (vision_projection 4096→6656). No biases.
  - `v.patch_embd.weight [14,14,3,1536] F16` and `v.patch_embd.weight.1 [14,14,3,1536] F16`
    (the two temporal slabs of the pt=2 Conv3d patch embedding, split at conversion).
  - `v.position_embd.weight [1536,1024] F32` (32x32 base grid, 1024 positions).
  - `v.pre_ln.{weight,bias} [1536] F32`; `v.post_ln.{weight,bias} [1536] F32`.
  - Per layer `v.blk.N`: `attn_q/k/v/out .weight [1536,1536] F16 + .bias [1536] F32`;
    `ffn_up.weight [1536,8960] + bias [8960]`; `ffn_down.weight [8960,1536] + bias [1536]`;
    `ln1.{weight,bias}`, `ln2.{weight,bias}`. (16 tensors × 50 = 800; 800+10 = 810.)
- Text GGUF (`r72_vision_text_gguf.txt`): 731 tensors, 42 metadata keys, arch `muse-glimmer`,
  52 blocks, embed 6656, ffn 19968, 32 heads / 2 KV, head dim 128, rope base 500000
  (local SWA layers only; full layers NoPE), sliding window 2048, layer pattern 3 local + 1
  global, logit_scale 0.19611613, final logit softcap 20, vocab 202048 (200000 BPE + 2048
  special). **No `clip.*`/vision keys or vision tensors in the text GGUF.**
- Special tokens relevant to vision (confirmed via GGUF metadata and `inferdna2 tok`):
  - 200080 `<|image_start|>`, 200081 `<|image_end|>`, 200082 `<|vid_start|>`,
    200083 `<|vid_end|>`, 200090 `<|image|>`, 200091 `<|video|>`, 200092 `<|patch|>`,
    200007 `<|eom|>`, 200008 `<|eot|>`, 200022 `<|start|>`, 200023 `<|message|>`.
  - `inferdna2 tok <text.gguf> "<|image_start|><|patch|><|image_end|><|image|><|video|><|vid_start|>"`
    → `[200000, 200080, 200092, 200081, 200090, 200091, 200082]` (BOS 200000 prepended);
    note `roundtrip_ok: false` because `tok` re-encodes text with BOS handling — no impact.
- `tools/ref/muse_chat_template.j2` (identical to model `tokenizer.chat_template`):
  renders image content parts as `<|patch|>` (line 44) and video as `<|video|>` (line 46); the
  `esc()` macro neutralises literal `<|` and `<image>`/`<video>` in caller text so only
  structured media parts produce placeholders.

## 4. Reference architecture (HF `meta-models/Muse-Glimmer-1.5-30B` + llama.cpp master)

Sources downloaded under `tools/ref/r72_vision_src/`:
- b13413 (b8d32bd4f) mtmd files: `tools_mtmd_*.{cpp,h}`, `tools_mtmd_models_*.cpp`, `ggml_include_ggml.h`.
- master mtmd + `conversion_muse_glimmer.py` + `src_models_muse-glimmer.cpp` in
  `tools/ref/r72_vision_src/master/`.
- HF `config.json`, `processor_config.json`, `README.md`, `chat_template.jinja`,
  `image_processing_muse_glimmer.py`, `processing_muse_glimmer.py`, `modeling_muse_glimmer.py`,
  `vision_utils.py` in `tools/ref/r72_vision_src/hf/`.

### 4.1 Preprocessing (HF `MuseGlimmerImageProcessor`, `processor_config.json`)
- Decode → RGB u8. `do_convert_rgb=true`, `do_rescale=true` (1/255), `do_normalize=true`,
  mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5].
- Target size: `smart_resize(H, W, patch_size=14*merge_size=28, max_tokens)` with
  `max_tokens` default **1024** (model max 4096; llama.cpp caps to 1024 by default, raise with
  `--image-max-tokens`):
  - ideal_h = H/28, ideal_w = W/28, ratio = ideal_w/ideal_h.
  - if ideal_h*ideal_w > max_tokens: ideal_h = sqrt(max_tokens/ratio); ideal_w = ideal_h*ratio.
  - candidates = {floor,ceil}(ideal_h) × {floor,ceil}(ideal_w), keep h,w>=1 and h*w<=max_tokens,
    pick min |h/w - H/W| (tie: larger token count). Target size = (h*28, w*28).
  - 896x896 → 896x896 (32x32 merged cells, 64x64 raw patches → 1024 output tokens).
  - 896x448 → 896x448 (64x32 patches → 512 output tokens).
  - 64x64: ideal = 64/28 = 2.29 → candidates among {2,3}² under 1024; target is a multiple of 28
    (e.g. 84x84 or 56x56 depending on aspect; square 64x64 → candidates both 2 and 3 with equal
    distance? h/w=1 for (2,2) and (3,3); tie → larger n_tokens = 9 → 84x84 → 6x6 patches →
    9 output tokens). Non-square handled by the same rule.
- Resize directly to target (H,W) as a stretch, **no padding**: torchvision resize with
  `PILImageResampling.LANCZOS` (PIL resample=1) and `antialias=True`.
- Patchify: `grid_h = H/14`, `grid_w = W/14`; per patch flatten as
  `(channel, temporal2, 14, 14)` with temporal slot duplicated (same pixel both slots) →
  `patch_dim = 2*3*14*14 = 1176`; token order h-major, w fastest.
- `pixel_values` is [grid_h*grid_w, 1176] float32. Patch embedding is a bias-free Linear
  1176→1536 equivalent to `conv2d(w0, x) + conv2d(w1, x)` (conv0 from `v.patch_embd.weight`,
  conv1 from `.1`) over the 3-channel 896x896 image, kernel 14, stride 14.
- Note HF `pixel_values` are float32; bf16/f16 is used inside the model.

### 4.2 Vision tower forward (exact shapes for WxH image, W=H=896 unless noted)
Let `Wp = W/14`, `Hp = H/14`, `N = Wp*Hp` (4096).
1. Patch embed: `x = conv0(img) + conv1(img)` → `[N, 1536]`; or equivalently `conv2d(w0+w1, img)`
   (linear, so folding the two 14x14x3x1536 kernels at load time is exact up to fp rounding).
2. Position embedding: base `[32,32,1536]` from `v.position_embd.weight` (row-major h*32+w),
   bilinear resample with half-pixel centres (`align_corners=False`), zero padding, to `(Wp,Hp)`;
   token (h,w) reads base at (w,h). Add to patches (1.5: no W/H swap; 1.0 swapped).
3. `ln_pre`: LayerNorm (weight+bias, eps 1e-5).
4. Window reorder: `sp_perm` groups patches into 32x32-patch windows: windows row-major
   (`wy` outer, `wx` inner), patches row-major within window. For 64x64 patches → 2x2 windows of
   1024 tokens each. `pos_w = (x+1)`, `pos_h = (y+1)` in this permuted order.
5. 50 encoder layers (LayerNorm eps 1e-5, weight+bias; no qk norm; no cls/register tokens):
   - `h = h + attn(ln1(h))`: q,k,v,o 1536→1536 with bias; 16 heads × 96; scale 1/sqrt(96);
     **2D RoPE** on Q and K per head, interleaved/NORM pairs: dims 0..47 (24 pairs) use
     `pos_w` (x+1), dims 48..95 (24 pairs) use `pos_h` (y+1); frequencies
     `10000^(-2j/48)`, j=0..23. (In HF this is `rotate_half` layout; llama.cpp GGUF stores
     un-permuted NORM/interleaved Q/K weights, see `_unpermute_for_rope` in conversion.)
   - Attention mask: layer `il` is **global** if `il == 49` or `(il+1) % 4 == 0`
     (il = 3,7,11,...,47,49 → 13 global layers, 37 window layers). Window layers:
     block-diagonal 32x32-patch windows (1024 tokens each for 896x896); non-causal.
   - `h = h + ffn(ln2(h))`: up 1536→8960 (+bias), exact-erf GELU, down 8960→1536 (+bias).
6. Un-permute (`inv_perm`) back to raster order, `ln_post` LayerNorm, then **pixel shuffle**
   (factor 2): for each output cell `o = (oy, ox)` and spatial neighbour
   `s = 0..3` = (top-left, top-right, bottom-left, bottom-right) of the 2x2 block, gather
   `x[c, src]`; output channel ordering is `out[4*c + s] = x[c, src(o,s)]` (hidden dim c outer,
   s fastest) → `[4096, 6144]` where 6144 = 4 × 1536. `n_out = (Wp/2)*(Hp/2)` = 1024 for 896².
   (ggml code: `ds_perm` gather → reshape(1536, 4, n_out) → permute(1,0,2) → reshape(6144, n_out).)
7. Adapter + projection (all bias-free, exact-erf GELU after fc1 and fc2):
   `mm.0`: 6144→4096, GELU; `mm.1`: 4096→4096, GELU; `mm.2`: 4096→6656. → `[n_out, 6656]`.
8. Weight-less RMSNorm (eps 1e-5), no weight. In HF this is `perception_emb_norm` applied in
   `get_image_features`; in llama.cpp it is folded into the text graph's first op
   (`inpL = build_inp_embd(tok_embd); inpL = build_norm(inpL, nullptr, nullptr, RMS, -1)`),
   which also normalizes text token embeddings. **Inferdna2 must apply the same weightless RMS
   norm (eps 1e-5) to the 6656-dim image vectors before/at input to text layer 0**, consistent
   with how its Muse CPU backend already norms token embeddings.
9. Text splice: `<|image_start|>` (200080) token, then `n_out` image vectors at consecutive
   positions, then `<|image_end|>` (200081) token. For 896²: 1042 content tokens total
   (`<|start|>user<|message|>` prefix + image_start + 1024 + image_end + prompt text + `<|eot|>` +
   `<|start|>assistant`); prompt length ≈ 1100 tokens with the 20-token prompt, used with `-c 2048`.
   In llama.cpp the 1024 image positions are fed as embedding rows (`batch.embd`) with 1D
   sequential positions; the token id at those positions is irrelevant (HF uses 200092
   `<|patch|>` for all 1024 and replaces their embeddings via `masked_scatter`). Text layers:
   local SWA RoPE at 500000 window 2048 for 3 of 4 layers, full layers NoPE.
   Template expansion (HF `MuseGlimmerProcessor.replace_image_token`):
   `"<|image_start|>" + "<|patch|>" * (grid_h*grid_w/4) + "<|image_end|>"`.

### 4.3 Reference checks available locally
- `tools/ref/r72_vision_llama/b13565/llama-mtmd-debug.exe` (internal debug tool) can dump
  intermediate graph tensors via `common_debug_cb_eval` for a synthetic raw f32 image:
  `-m <text.gguf> --mmproj <mmproj> -p encode -n 896 --image gray` (or `cb`, `red`, `rainbow`);
  `-p preproc` for preprocessing. It uses `mtmd_debug_encode_image` (skips preprocessing) and
  prints named tensors (`after_posemb`, `encoder_out`, `projected`, …). This is the best hook
  for numeric validation of an inferdna2 ViT implementation (run on b13565; b13413 cannot load
  this mmproj). Not run in this probe due to the time-box (encode alone ≈ 50–65 s + model load).
- End-to-end caption: b13565 run 1/run 2 logs above (deterministic greedy, temp 0, top-k 1,
  seed 1). Expected: red/blue/white stripe description.
- `inferdna2 tok` already round-trips all image special tokens.

## 5. Implementation plan for inferdna2 (what is needed)

Integration points observed (read-only): `crates/inferdna2-engine/src/muse_cpu.rs` (Muse CPU
backend: token_embd dequant + weightless RMSNorm, `forward_chunk`, prefill, IQ3/Q4/Q5 kernels),
`crates/inferdna2-cli/src/main.rs` (`run`/`chat`, muse-glimmer CPU backend),
`crates/inferdna2-serve/src/session.rs` (prompt rendering/tokenize/prefix cache),
`crates/inferdna2-model/src/lib.rs` (GGUF config), `crates/inferdna2-tokenizer`,
`crates/inferdna2-serve/src/capabilities.rs` (currently lists `multimodal.vision` as Missing).
No image-decoding crate is currently a dependency (workspace deps are ash, memmap2, serde,
serde_json, minijinja, fancy-regex).

1. **mmproj loader** (`--mmproj <path>` on run/chat/serve/bench; serve: image_url content):
   open GGUF via `inf-gguf`; require arch `clip`, `has_vision_encoder`, `projector_type` in
   {`muse-glimmer-1.5`, optionally `muse-glimmer`}; read hparams (1536/8960/50/16/eps 1e-5/mean
   & std/merge 2/patch 14); mmap tensors (mm.0/1/2, v.patch_embd.weight(+.1), v.position_embd,
   v.pre_ln/post_ln, v.blk.N.*). 3.67 GB F16/F32 — mmap, no copy.
2. **Image decode**: PNG/JPEG → RGB8. Add a small decoder dependency (e.g. `png` +
   `jpeg-decoder`/`zune-jpeg`) or use `image` crate. (No such dep exists today.)
3. **Preprocess**: smart_resize vs `patch_hw=28`, `max_tokens=1024` default
   (`--image-max-tokens` up to 4096); resize stretch to (H,W) with Lanczos-3 antialiased
   (must match PIL/torchvision closely; exactness matters most for non-896 inputs; for native
   896x896 there is no resize); rescale 1/255, normalize (x-0.5)/0.5; produce planar RGB float
   `[3,H,W]` (or per-patch `[N, 1176]`/im2col).
4. **ViT forward** (CPU first, in a new `muse_vision.rs`; F16 weights converted/dequantized to
   f32 per matmul or kept f16):
   - fold patch kernels: `Wp = w0 + w1` (1536×14×14×3) then conv2d stride 14 (or im2col GEMM);
   - add bilinear-interpolated pos emb (half-pixel, zero pad; for 1.5 W/H not swapped);
   - `ln_pre`; window permute (32×32 windows, row-major); for each of 50 layers:
     LN → QKV (bias) → 2D RoPE on Q/K (48 W dims + 48 H dims, pairs interleaved, 1-indexed) →
     window/global non-causal attention scale 1/sqrt(96) → O + bias → residual; LN → FFN up
     (8960, GELU-erf) → down → residual. Mask: block-diagonal for sparse layers, none for
     global (il==49 or (il+1)%4==0). Work in window-permuted order for locality; un-permute at
     end (or fold into pixel shuffle gather).
   - `ln_post`; pixel shuffle gather/indexing (6144 = 4×1536, s fastest within channel block);
     adapter mm0→gelu→mm1→gelu→mm2 (no bias); optional weightless RMSNorm eps 1e-5.
   - Matmuls: reuse existing CPU GEMV/GEMM approach (or a simple f32/f16 GEMM with rayon/thread
     pool like MusePool); the 50 ViT layers are dense 1536×1536 + 1536×8960; per-token
     ~1.88e9×2 FLOPs → 4096 tokens ≈ 15.4 TFLOPs + ~0.15 TFLOPs attention. The measured
     llama.cpp CPU time is 47–63 s on 16 threads, so a straightforward AVX2/f32 GEMM should be
     within 2–3× of that.
5. **Prompt / token splice**:
   - Chat rendering: allow user content parts with `type=image` (CLI `--image file` or
     repeated; serve: OpenAI `image_url` data URLs/files). The existing minijinja template
     already emits `<|patch|>` per image.
   - After rendering, expand each `<|patch|>` placeholder to
     `[<|image_start|>] + [n_out image positions] + [<|image_end|>]` in the token/position
     plan. Either (a) tokenize with `parse_special` and replace the single placeholder id
     200092 with 200080, N×200092, 200081 while marking the N positions for image vectors, or
     (b) build `Vec<TokenOrEmbed>` parts. Keep image-start/end as normal text token embeddings;
     use image vectors for the N positions. Literal `<|patch|>` in user text is already escaped
     by the template's `esc()`.
   - Feeding: extend the Muse CPU runner prefill/forward path to accept an optional
     `image_embeds: &[(start_pos, &[f32])]` or a per-token `Vec<Option<Vec<f32>>>`; when a
     position has an image vector, skip token_embd lookup and (if not already done) apply
     weightless RMSNorm(eps 1e-5); positions advance sequentially; KV/attention logic unchanged.
     Snapshot/prefix-cache: positions are ordinary tokens; snapshot must include the image
     region (no special handling if the prompt token array marks image positions stable).
   - `--ctx` must hold ≥ 1024 + prompt + generated; `-c 2048` used in tests (image ≈ 1100
     tokens with prompt). `--image-max-tokens` can raise the 1024 default up to 4096 (4× cost).
6. **Validation against llama.cpp** (all with b13565 since b13413 can't load 1.5):
   - Encoder: run `llama-mtmd-debug.exe -p encode -n 896 --image gray` (and `cb`/`red`) and
     compare `after_posemb`, `encoder_out` [6144,1024], `projected` [6656,1024] against the
     inferdna2 ViT (needs a small debug dump in inferdna2; or compare projected RMS/statistics
     first, then full array). Start with `projected` before adding perception norm, then after.
   - Preprocess: 896x896 passthrough is the easy case; test 64x64 and 896x448 for smart_resize
     and Lanczos; compare final output text.
   - End-to-end: `-m text --mmproj mmproj --image r72_vision_test.png -p "What are the main
     colors in this image? Reply in one short sentence." -n 96 --temp 0 --top-k 1 --seed 1
     --jinja` → expect the same "red, blue, white / top half left red right blue / middle white
     stripe" reasoning (b13565 run 2 partial stdout). Run 1 prompt ("Describe the colors ...")
     is also deterministic at temp 0.
   - Logits: llama.cpp mtmd-cli doesn't print logits; can use first N generated token IDs/text
     as a greedy parity check (inferdna2 `run --prompt-ids` / text output), or `--dump-logits`
     for the text prompt prefix (no image) to validate the template splice separately.
7. **Cost/blockers/risks**:
   - Image encode CPU: ~47–63 s (llama.cpp b13565, 16 threads, 896²); +1024-token text prefill
     (~40–80 s at Muse CPU prefill rate) + decode (~1 tok/s order, 20 tokens ≈ tens of s).
   - Memory: mmproj 3.67 GB F16 mmap + activations (4096×1536 f32 = 25 MB per buffer; a f32
     4096×4096 mask = 64 MB, avoid by per-window attention); text model 10.7 GB mmap.
   - Biggest correctness risks: (a) using 1.0 graph (conv0 only / swapped pos W/H) — wrong
     embeddings; (b) preprocessing resize mismatch (Lanczos antialias, half-pixel pos-emb
     sampling, smart_resize tie-breaking); (c) forgetting weightless RMSNorm on image vectors
     (or applying a weighted one); (d) pixel-shuffle channel ordering (s fastest vs c fastest)
     and window/global layer pattern (il==49 and (il+1)%4==0); (e) 2D RoPE layout (W dims
     first, H dims second, 1-indexed, NORM pairs) and Q/K permutation;
     (f) placeholder expansion count `n_out = (Hp/2)*(Hp/2)` and `<|image_start|>` /
     `<|image_end|>` flanking; (g) template needs media parts, not text with a literal
     `<|patch|>` (esc() would neutralise a literal `<|patch|>` as `< |patch|>`).
   - Local build b13413 is unsuitable for 1.5 reference; use b13565 (or newer) for validation.
     A 1.0-only mmproj would run on b13413, but the available mmproj is 1.5.
   - Video is out of scope here (1.5 adds frame pooling factor 2, `<|vid_frame_separator|>`,
     time metadata tokens; not probed).
   - CPU decode speed may make full answers slow; greedy short runs are feasible.

## 6. Artifacts / logs

- `tools/ref/r72_vision_mtmd_help.txt` — b13413 `llama-mtmd-cli --help`.
- `tools/ref/r72_vision_mtmd_debug_help.txt` — b13413 `llama-mtmd-debug --help`.
- `tools/ref/r72_vision_mmproj_gguf.txt` — `inferdna2 gguf` on mmproj (metadata + all 810 tensors).
- `tools/ref/r72_vision_text_gguf.txt` — `inferdna2 gguf` on text model (metadata + tensors).
- `tools/ref/r72_vision_inspect.py` / `r72_vision_inspect.txt` — full metadata values, tensor
  names/shapes, special tokens, token ids.
- `tools/ref/r72_vision_make_png.py`, `r72_vision_test.png`, `r72_vision_test64.png`,
  `r72_vision_test_circle.png`, `r72_vision_test_wide.png`.
- `tools/ref/r72_vision_run1.out/.err/.status` — **b13413 failure** (exit 1, 2.8 s,
  unknown projector type).
- `tools/ref/r72_vision_run_b13565.out/.err/.status` + `r72_vision_run1_b13565.stdout.txt` —
  **b13565 run 1** (exit 0, 225 s, encode 63.2 s, 20-token reasoning output).
- `tools/ref/r72_vision_run2_b13565.out/.err/.status` (status not written; killed) +
  `r72_vision_run2_b13565.stdout.txt` — **b13565 run 2** (encode 47.4 s; killed after ~10 min
  decode; partial stdout has full correct image description).
- `tools/ref/r72_vision_llama/b13565/` — extracted official CPU build b13565 (commit 223a76a1f);
  `tools/ref/r72_vision_llama/llama-b13565-bin-win-cpu-x64.zip`.
- `tools/ref/r72_vision_src/` — upstream sources: b13413 mtmd files, `master/` (master mtmd,
  `conversion_muse_glimmer.py`, `src_models_muse-glimmer.cpp`), `hf/` (HF config, processor,
  image processor, modeling, vision_utils, README, chat template).
- `tools/ref/r72_vision_mmproj_muse-glimmer.gguf` — **not created** (patching projector_type was
  considered and rejected as semantically wrong for 1.5; no patched copy exists).
