# Round 75 handoff — Muse-Glimmer-1.5 vision (CPU) + DFlash2 asset acquired

Follow-up to `round74_handoff.md`. Current docs: README, M6 §2.74-§2.79,
STRETCH_STATUS §7, REQUIREMENTS, IMPLEMENTATION_PLAN, ARCHITECTURE ADR-13,
ENGINE_FLOW §4b, m6_validation Round 75.

## Vision: what landed
- **`crates/inferdna2-engine/src/muse_vision.rs`** (new; deps in engine Cargo:
  `matrixmultiply 0.3`, `png 0.18`, `jpeg-decoder 0.3`):
  - `MuseVision::open(mmproj)`: validates `clip` arch, `clip.vision.projector_type
    == "muse-glimmer-1.5"` (rejects 1.0), geometry 14/1536/8960/50/16x96/merge
    2/6656 and pos table `[1536,1024]`.
  - `encode_file`/`encode_rgb`: PNG/JPEG decode -> smart_resize (28px merged
    cells, max_tokens 1024; llama larger-token tie) -> Lanczos3 antialias
    stretch resize -> normalize (mean/std 0.5 from metadata) -> patchify
    `[c][ky][kx]` -> folded conv w0+w1 (`v.patch_embd.weight` / `.1`,
    GGUF `[kw,kh,c,out]`) -> f16->f32 parallel conversion -> `matrixmultiply::
    sgemm` across `MusePool` (weights row-major `[out][in]`, B transposed via
    `rsb=1, csb=k`; tokens split per worker) -> border-clamp pos resample
    (base `[h*32+w]`, token (h,w) reads base (h,w)) -> LN(eps 1e-5) -> window
    order (32x32 patch windows, windows row-major, patches row-major within) ->
    50 layers (LN1, Q/K/V with biases, 2D NORM RoPE adjacent pairs dims 0..47
    pos_w=w+1 / 48..95 pos_h=h+1 theta `10000^(-j/24)`, non-causal 16-head
    attention over window groups for 37 layers or full image for il=3,7,...,47,49,
    O+bias residual, LN2, up 8960 + GELU-erf, down + bias residual) ->
    unpermute -> LN post -> 2x2 pixel shuffle `out[4c+s]`, s=TL,TR,BL,BR -> adapter
    mm0/1/2 (GELU-erf, no bias) -> raw `[n_out][6656]`.
  - `encode_normalized_rgb` (reference-raw f32 path; expects target size) used
    by ignored test `vision_encode_synthetic_reference` (`INF_VISION_PATTERN=
    gray|red|cb`, `INF_VISION_MMPROJ`, `INF_VISION_DUMP`); fast tests:
    `smart_resize_matches_muse_rules`, `window_plan_64...`, `gelu_and_pos_axis_sanity`.
  - Perf: 896x896: 1024 embeddings in **37.1-47.9 s** (16 threads, GW2 loaded)
    vs llama b13565 45.5-45.6 s (no callback); 64->84 (9 emb) 3.9-7.5 s.
    `INF_VISION_THREADS`, `INF_VISION_PROGRESS=1`, `INF_VISION_ONLY=1`,
    `INF_VISION_DUMP=<dir>`.
- **Image injection**: `MuseCpu` field `image_ranges: Vec<(start_pos, rows)>`;
  `set_image_embeddings`/`clear_image_embeddings`; `image_row(abs_pos)`; in
  `forward_chunk_opts` embedding loop, an image row replaces token_embd
  dequant, then the existing weightless RMSNorm runs **once** (adapter returns
  pre-RMSNorm like llama.cpp `projected`; weightless RMSNorm eps 1e-5 matches
  text embed). `Runner::set_image_embeddings` (Muse only). Works with chunks,
  snapshots/prefix reuse, and verify (ranges are absolute text positions).
- **CLI** (`crates/inferdna2-cli/src/main.rs`): `run`/`chat` parse
  `--mmproj <gguf> --image <png|jpg>` (repeatable) `--image-max-tokens <n>`
  (default 1024). Requires chat rendering (`--raw --image` errors), Muse arch,
  `--mmproj` when images. Helpers `encode_muse_images` (prints `[vision]` lines),
  `expand_muse_image_tokens`: each template `<|patch|>` (200092) becomes
  `<|image_start|>` (200080) + n_out × `<|patch|>` + `<|image_end|>` (200081);
  returns `(ids, ranges)`; errors if placeholder/image counts differ. `chat`
  keeps first user message's images across turns (re-expands history per turn,
  re-installs ranges at current positions); `/clear` drops images; `run` prints
  expanded prompt token count.
- **Template**: `ChatMessage` gained `pub images: usize`; `Tokenizer::render_chat`
  serializes content as string (0 images) or parts `[{type:image}×N, {type:text,
  text}]`; template rewrite `.replace("part.get('type', '')", "part['type'] |
  default('')")`, same for `text` (and no-default forms). Other initializers set
  `images: 0`.
- **Capabilities/flow**: Muse `multimodal.vision` -> **Partial** (run/chat wired;
  serve image_url + non-square open); `engine.forward` notes; flow now 11 fast
  + vision partial + dflash2 missing; `collect_next` updated.

## Validation against b13565 (`r75_vision_ref_facts.md`, `r75_vision_ref_*`)
- Reference encode dumps are **corners+sums, not full arrays** (`-p encode -n
  896 --image gray|cb|red`; 1794 nodes; corners 4 decimals; f32 sum bias
  0.2-0.5%). `-p preproc` prints nothing.
- Our gray raw-0.5 run (`INF_VISION_PATTERN=gray`) vs reference corners:
  - after_posemb max 0.000050; pre_ln 0.000047; encoder_out 0.000492;
    after_inv_perm 0.000439; projected max 0.011316 (at value 10.594; ~0.1%).
  - sums: after_posemb -595600.0 vs -595567.1; pre_ln 111367.4 vs 111496.0;
    encoder_out 1732.50 vs 1732.08; projected 25422.15 vs 25426.59 (0.017%);
    layer_out-49 641.84M vs 641.83M.
  - Structural facts verified by reference: conv layout/fold, pos `h*32+w`,
    border-clamp (HF zero-pad differs by 0.0487 at corner), window 32×32 patches,
    2D RoPE layout, pixel shuffle, adapter; flash-attn f16 K/V means only
    approximate f32 parity.
- **End-to-end parity**: `run --image r72_vision_test.png --prompt "What are
  the main colors in this image? Reply in one short sentence." --max-new 16
  --temp 0 --token-ids` -> generated text exactly b13565's 16-token reference:
  ` to=self<|message|>We need to answer: What are the main colors in this image`
  (ids `[328,19669,200023,2991,1657,328,3168,38,2473,583,290,3081,14476,310,
  544,3371]`). Vision 47.9 s; prompt 1182 tokens vs reference 1193 (**missing
  `Current date: 2026-12-21.` line**; tokenizer env has no `strftime_now`, ~11
  tokens; output identical); text prefill 322 s under GW2 load (3.7 t/s; prompt
  compute still 2.5-2.7× behind llama); 16-gen 12.9 s (GW2-loaded).
- 64x64 smoke: `run` prompt 161 tok ids `[328,19669,200023,2991,1657,328,10536,
  3371]`; `chat --image` prompt 160 tok, 4 gen ` to=self<|message|>We`; guards
  (`--raw --image`, missing `--mmproj`) verified.
- Unit tests: engine 32 passed + 2 ignored (microbench + synthetic encode);
  workspace pass; flow output `r75_muse_flow_final.txt`; test log
  `r75_workspace_tests.txt`.

## DFlash2 asset (downloaded, runtime not started)
- Asset: `S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1,883,987,232 B =
  1.755 GiB; sha256 `06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9`
  verified vs HF LFS). URL: `https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
  (note Q4_K_M is at repo root; `dflash/` holds Q8_0/BF16/NVFP4). Report
  `tools/ref/r75_dflash_asset.md` + parser/logs `r75_dflash_*`.
- Arch `dflash`, 81 tensors/38 keys: 5 layers hidden 6656/FFN 19968, 32/8 heads
  ×128, `block_size=16`, `conv_kernel_size=2/group=16`, `selector_rank=256/
  top_k=16`, `target_layers=[2,14,26,38,50]` (inputs to 0-based target layers =
  residual after layers 1,13,25,37,49), mask token 201818, all-SWA 2048, rope
  500000; Q4_K 36 / BF16 13 / F32 32; 5 blocks×15 tensors (incl.
  `attn_conv_base`/`ffn_conv_base` `[6656,2,2]` without `.weight`,
  `attn_conv_proj.weight`/`ffn_conv_proj.weight` `[6656,1664]` BF16),
  `fc.weight [33280,6656]` Q4_K, `enc.output_norm`/`output_norm`,
  `selector_{predecessor,successor}.weight [256,202048]` BF16,
  `selector_hidden.weight [6656,256]` BF16. **No token_embd/output** (shares
  Muse target). Selector uses **raw** target logits (no logit_scale/softcap) per
  absent metadata; raw target `token_embd` rows for anchor/MASK; draft KV all-SWA
  so ~2064-token ring suffices; verify block 16 → needs SPEC_MAX_DRAFTS > 8
  (currently 8) or clamp.
- Not implemented: loader (`dflash` arch), target taps capture (MuseCpu keeps
  only layers' residual; add capture at pos/loop top for layers 2,14,26,38,50),
  fc+RMSNorm encoder, per-draft-layer KV injection, conv (base+proj) attention
  and FFN gating, mask tokens, non-causal draft block (16 tokens, <=15 mask
  slots), selector lattice walk, KV injection + `verify_drafts` integration
  into Session `--spec draft` (Muse currently rejects draft/mtp). Runner path
  currently loads `--draft` only as dense (arch must be `dflash`).

## Remaining / next priorities
1. **Vision polish (small/medium)**:
   - serve `/v1/chat/completions` `image_url` (data: base64 and/or local path) +
     multi-image history; ServerOpts `--mmproj`; parse content parts into
     ChatMessage.images + per-message image data; expansion each request;
     likely reuse CLI helpers in a shared module.
   - non-square encode validation (896x448/448x896/64x64/100x100): smart_resize
     agrees with llama table; resize Lanczos may differ from Pillow; compare
     b13565 captions (need a PNG input; debug only accepts raw patterns) or
     add b13565-style raw pattern for non-square via `INF_VISION_PATTERN` + custom
     `encode_normalized_rgb` size; check pos resample mapping for non-square.
   - `Current date` line: add `strftime_now` in tokenizer (e.g., `time` crate
     local date `%Y-%m-%d`) so prompt count matches llama (1182 -> 1193) and
     date-sensitive prompts are faithful; verify no snapshot/token drift.
   - Optional: full-attention memory/threads tuning; b13565 flash-attn f16 K/V
     parity not needed.
2. **DFlash2 runtime (large)**: read `r75_dflash_asset.md` + upstream
   `r75_dflash_llama_{dflash,dflash2,speculative}.cpp`; implement `muse_dflash.rs`
   (loader for `dflash` arch; Q4_K block weights; capture Muse target residual
   at layers 2,14,26,38,50; fc 33280→6656 > RMSNorm; per-draft-layer K/V
   projection + RoPE; conv attention `out[t]=Σ_tap weight[t,tap]·x[t-tap]`,
   weight[ch,tap,side]=base+proj(h) groups 16; FFN gate/up/down + conv; mask
   201818; selector lattice 16×16; raw logits), then Session `--spec draft`
   path for Muse (load `dflash` draft, draft block 16, verify_drafts target
   greedy acceptance; raise SPEC_MAX_DRAFTS / clamp). Test greedy parity vs
   baseline on p2/short and measure accept/speedup; debug with env dumps.
   Until then, asset is local and `--spec prompt` works.
3. **Prompt compute**: real tiled int8 IQ3_XXS×Q8_K GEMM (~1 TFLOPS target vs
   current 349-387 GFLOPS); main remaining text speed gap (~2.5-2.7× prompt).
   Vision encode is already near llama (37-48 s vs 45.5 s); text prefill 1182
   tokens is the slow part for images (322 s loaded; ~70-90 s quiet).
4. Snapshot/CLI tests, vision serve tests, optional image tokens cost note
   (1024 text positions per 896² image).

## Useful commands
- Build: `cargo build --release 2> tools\ref\r75_build.err`
- Tests: `cargo test --release --workspace *> tools\ref\r75_workspace_tests.txt`
  (engine 32 +2 ignored; gguf 7; model 1; serve 4; tokenizer 1)
- Vision encode+run: `.\target\release\inferdna2.exe run <model> --prompt "..."
  --image tools\ref\r72_vision_test.png --mmproj S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf --max-new 16 --temp 0 --token-ids --ctx 2048`
- Vision-only: add `INF_VISION_ONLY=1 INF_VISION_PROGRESS=1 INF_VISION_DUMP=<dir>`.
- Synthetic reference: `INF_VISION_PATTERN=gray INF_VISION_DUMP=<dir> cargo test
  --release -p inferdna2-engine muse_vision::tests::vision_encode_synthetic_reference -- --ignored --nocapture`
  (cargo test cwd = crate dir → dump path resolves there unless absolute; use
  absolute `S:\work\inf\tools\ref\...`).
- Compare: `python tools\ref\r75_vision_compare.py` (expects
  `tools\ref\r75_vdump_gray`; gray reference dump).
- E2E reference command for b13565: see `r75_vision_ref_gen.status.txt`.
- Kill leftover: `Get-Process inferdna2,llama-mtmd-cli,llama-mtmd-debug -ErrorAction SilentlyContinue | Stop-Process -Force` (own only).
- DFlash asset inspection: `.\target\release\inferdna2.exe gguf S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf | ...` (UTF-16 output; use `-Encoding Unicode`).

## Logs / refs
- `r75_build.err`, `r75_workspace_tests.txt`, `r75_test_vision.txt`,
  `r75_vision_e2e_896.txt`, `r75_vision_896{,b}.txt`, `r75_vision_smoke64*.txt`,
  `r75_vision_chat64.txt`, `r75_vision_synth_gray.txt`, `r75_vdump896/`,
  `r75_vdump_gray/`, `r75_muse_flow_final.txt`, `r75_vision_compare.py`
- `r75_vision_ref_facts.md`, `r75_vision_ref_*`, `r75_vision_{run,parse,
  analyze,verify,verify_conv,preproc_vectors}.py`
- `r75_dflash_asset.md`, `r75_dflash_*`
- `round75_handoff.md`, `round74_handoff.md`, `round73_handoff.md`,
  `round72_handoff.md`, `round70/71_handoff.md`
